#!/bin/bash
# Starts DeepSeek-V4.1-Flash-1017 on one 8xB300 node from the delivery image, by digest, as it serves on the production
# node since 12-10: p3d5 (3 prompt + 5 decode ranks, the image's serve.sh default), the engine on 127.0.0.1:30001 only
# (the node's tunnel forwards there; never --network host: serve.sh binds 0.0.0.0:8100 inside the container).
#
# The code is the image's own: DeepInfer dsv41flash-delivery-1210 and this recipe's dsv41flash-delivery-1210, file
# for file; nothing is mounted over it. Every engine setting comes from the image's start.sh, serve.sh and
# allon_v11.env, SWA replay included (serve.sh exports DEEPINFER_MOONCAKE_SWA_REPLAY=1); this script passes no -e
# for them. It passes only what is the node's:
#   NP_RDMA=0          no RDMA on the node (the image defaults to 1 = Mooncake over the eight RoCE bonds); set
#                      DSV41_RDMA=1 on a node whose NICs are cabled, which also adds /dev/infiniband
#   NP_GPU_MEM=0.85    with NP_RDMA=0 the NVLink engram peer table is back (about 23 GB per GPU); 0.89 is for RDMA
#   the API key and the gateway's hold key, as files; the served model name the gateway sends
# Mounts: the weights, the two key files (each on its own, read-only; not the secrets directory), the NUMA overrides
# (optional), the logs and the JIT cache.
#
#   DSV41_ROOT=/data0/deepinfer ./launch_dsv41_delivery.sh          # start (the container keeps restarting)
#   ./launch_dsv41_delivery.sh --dry-run                            # print the docker run, start nothing
#   ./launch_dsv41_delivery.sh --check                              # have docker parse the same spec (no GPUs, no
#                                                                   # port, entrypoint true): run it before stopping
#                                                                   # anything live; --dry-run only prints
# --check skips the container-name, port and /dev/shm checks, so it can run while the old engine still holds them;
# its one side effect is creating the logs and JIT-cache directories (as you, not root) if they are missing.
# Any other argument is refused: only no argument starts the engine.
#
# --restart unless-stopped is intended: on the production node the engine must come back by itself after a host or
# dockerd restart (it then takes all 8 GPUs again). It also means that when start.sh gives up after three warm-ups and
# exits 1, Docker starts the cycle again. To stop it then (or at any time), stop the container, which keeps it and its
# logs: `docker update --restart no dsv41-delivery && docker stop -t 60 dsv41-delivery`, then read
# $DSV41_LOGS/server.best.log. Set DSV41_RESTART=on-failure:3 (or no) to bound it on a node that is not serving.
#
# Host shared memory: with --ipc host the Mooncake DRAM segment (512 GB, the image's NP_SEGMENT_SIZE default) lives in
# the host's /dev/shm, and serve.sh wants 64 GB free beyond that; the script refuses to start with less than
# DSV41_SHM_MIN_GB (default 576) free there.
#
# Never prints a key. Stops nothing: it refuses to start while the container name or 127.0.0.1:30001 is taken.
set -euo pipefail

IMAGE=${DSV41_IMAGE:-marscompute/deepinfer@sha256:986a7b8d96afd18a33584ee6c0acad574e22e2d5f7371aa0f45906bdc085b0ae}
NAME=${DSV41_NAME:-dsv41-delivery}
ROOT=${DSV41_ROOT:-/data0/deepinfer}
MODEL=${DSV41_MODEL:-$ROOT/models/DeepSeek-V4.1-Flash-1017}
SECRETS=${DSV41_SECRETS:-$ROOT/secrets}            # engine_api_key, hold_decision_key
LOGS=${DSV41_LOGS:-$ROOT/logs/delivery}
CACHE=${DSV41_CACHE:-$ROOT/cache/delivery-jit}
NUMA=${DSV41_NUMA:-$ROOT/numa}                     # node0, node1: files holding "0" and "1"
# DSV41_NUMA_OVERRIDES: "PCI=node ...", for a VM whose sysfs reports numa_node -1 for the NICs, e.g.
#   "0000:1c:00.0=0 0000:9d:00.0=1"; empty (the default) mounts none, as on the production node, whose sysfs is right.
NUMA_OVERRIDES=${DSV41_NUMA_OVERRIDES:-}
PORT=${DSV41_PORT:-30001}
SHM_MIN_GB=${DSV41_SHM_MIN_GB:-576}       # 512 GB Mooncake segment + serve.sh's 64 GB margin
RDMA=${DSV41_RDMA:-0}
GPU_MEM=${DSV41_GPU_MEM:-0.85}
SERVED_NAME=${DSV41_SERVED_MODEL_NAME:-deepseek-v4.1-flash}
RESTART=${DSV41_RESTART:-unless-stopped}

IN=/opt/dsv41/runs/np1m12
die() { echo "launch_dsv41_delivery: $*" >&2; exit 1; }
DRY=0 CHECK=0
# a typo such as --chek must not start the engine
case "$#:${1:-}" in
  0:) ;;
  1:--dry-run) DRY=1 ;;
  1:--check) CHECK=1 ;;
  *) die "usage: $0 [--dry-run | --check]; got: $*" ;;
esac
D=(docker); [ -w /var/run/docker.sock ] || D=(sudo docker)

[ -f "$MODEL/config.json" ] || die "no weights at $MODEL"
for f in engine_api_key hold_decision_key; do [ -s "$SECRETS/$f" ] || die "missing or empty $SECRETS/$f"; done
cmp -s "$SECRETS/engine_api_key" "$SECRETS/hold_decision_key" && die "the hold key must differ from the API key"

ARGS=(run -d --name "$NAME" --restart "$RESTART"
  --gpus all --privileged --ipc host
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576
  -p "127.0.0.1:$PORT:8100"
  -e NP_RDMA="$RDMA" -e NP_GPU_MEM="$GPU_MEM"
  -e API_KEY_FILE=/run/dsv41-secrets/engine_api_key
  -e NP_ARGS="--served-model-name $SERVED_NAME --hold-decision-key-file /run/dsv41-secrets/hold_decision_key"
  -v "$MODEL:/opt/dsv41/model:ro"
  -v "$SECRETS/engine_api_key:/run/dsv41-secrets/engine_api_key:ro"
  -v "$SECRETS/hold_decision_key:/run/dsv41-secrets/hold_decision_key:ro"
  -v "$LOGS:$IN/logs"
  -v "$CACHE:$IN/jitcache")
[ "$RDMA" = 1 ] && ARGS+=(--device /dev/infiniband)
for pair in $NUMA_OVERRIDES; do
  pci=${pair%%=*} node=${pair##*=}
  [ -f "$NUMA/node$node" ] || die "no $NUMA/node$node for $pair"
  # --mount, not -v: the colons in a PCI address break the -v src:dst:mode split ("invalid spec ... too many colons")
  ARGS+=(--mount "type=bind,source=$NUMA/node$node,target=/sys/bus/pci/devices/$pci/numa_node,readonly")
done
ARGS+=("$IMAGE")

if [ "$DRY" = 1 ]; then printf '%q ' "${D[@]}" "${ARGS[@]}"; echo; exit 0; fi
if [ "$CHECK" = 1 ]; then
  # the same mounts, env and image, without the GPUs, the port, -d and the restart policy (which --rm refuses)
  # NVIDIA_VISIBLE_DEVICES=void: the image sets it to all, so on a node whose default runtime is nvidia the check
  # container would get the GPU device nodes even without --gpus
  LIST_CHECK=(run --rm --name "$NAME-check" --entrypoint true -e NVIDIA_VISIBLE_DEVICES=void)
  for ((i = 4; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[i]}" in
      --gpus|-p|--restart) i=$((i + 1)) ;;
      *) LIST_CHECK+=("${ARGS[i]}") ;;
    esac
  done
  mkdir -p "$LOGS" "$CACHE"   # else docker creates them root-owned for the bind mounts
  "${D[@]}" "${LIST_CHECK[@]}" || die "docker refused the spec above; nothing was started"
  echo "docker accepted the spec (mounts, env, image); nothing was started"
  exit 0
fi

"${D[@]}" container inspect "$NAME" > /dev/null 2>&1 && die "a container named $NAME exists; stop or rename it first (this script removes nothing)"
[ -n "$(ss -Hltn "sport = :$PORT")" ] && die "port $PORT is in use on some address: $(ss -Hltn "sport = :$PORT" | awk '{print $4}' | paste -sd' ')"
shm_free_gb=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9)
[ "$shm_free_gb" -ge "$SHM_MIN_GB" ] || die "/dev/shm has ${shm_free_gb} GB free; the Mooncake segment needs ${SHM_MIN_GB} GB (DSV41_SHM_MIN_GB)"
mkdir -p "$LOGS"
# The image ships a warm JIT cache (about 1 GB) at $IN/jitcache; a mount would hide it, so the cache dir is seeded
# from the image first and later starts reuse what earlier ones compiled. The marker is written only after the copy
# finished, so a seed cut short is copied again (over what it left) on the next start.
SEED_MARK=.dsv41-seeded-from-image
if [ ! -f "$CACHE/$SEED_MARK" ]; then
  mkdir -p "$CACHE"
  "${D[@]}" run --rm --entrypoint bash -v "$CACHE:/seed" "$IMAGE" -c "cp -a $IN/jitcache/. /seed/ && echo $IMAGE > /seed/$SEED_MARK" \
    || die "seeding $CACHE from the image failed; run again to retry"
  echo "seeded $CACHE from the image's JIT cache"
fi
"${D[@]}" "${ARGS[@]}"
echo "started $NAME from $IMAGE; ready when curl -s http://127.0.0.1:$PORT/health shows \"status\":\"ok\" (about 8 min)"
