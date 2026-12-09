#!/bin/bash
# DeepSeek-V4.1-Flash-1017 on DeepInfer, one 8-GPU node: same-node 3P+5D (default), 2P+6D or 4P+4D with the Mooncake
# prefix cache. The image's ENTRYPOINT, after tini.
#
# PID 1 is tini, which reaps the engine ranks and forwards the stop signal here. This script:
#   1. maps DEEPINFER_SERVER_LAYOUT (p3d5, p2d6 or p4d4) to the server's two instance sizes and refuses any
#      other value, and appends the server's GPU memory share from DEEPINFER_SERVER_GPU_MEMORY_UTILIZATION;
#      refuses to start when the model or the API key is not mounted, a port the service needs is taken
#      or /dev/shm has under 64 GB free;
#   2. starts the Mooncake master and the DRAM segment, with the start scripts of the DeepInfer checkout,
#      and waits for them;
#   3. runs its arguments, the image's CMD (the server launch), with the layout's --prompt-dp-size,
#      --dp-size and --deployment and the --gpu-memory-utilization appended, in a process group of their own;
#   4. on SIGTERM or SIGINT, or when the server, the master or the segment exits, stops the
#      server's group, then the segment and the master, and unlinks the /dev/shm names this
#      container's processes held and left behind.
# Every setting and path is an ENV of the image; `docker run` sets at most DEEPINFER_SERVER_LAYOUT, and a host whose
# RoCE GID the detection below gets wrong may set NCCL_IB_GID_INDEX to a number.
set -uo pipefail

readonly MOONCAKE_SCRIPTS=${DEEPINFER_ROOT:-}/examples/mooncake_prefix_cache
readonly SHM_GUARD=$(dirname "$(readlink -f "$0")")/shm_guard.py
readonly LOG_DIR=${DEEPINFER_SERVER_LOG_DIR:-}
readonly STATE_DIR=/run/dsv41flash
readonly SHM_MIN_GB=64
# the server's --port, the Mooncake master's RPC, HTTP metadata and metrics ports, the segment's client port
readonly LIST_PORTS=(8100 50151 8180 9103 50152)
# docker stop waits 10 s by default before SIGKILL: the server gets 6 s, the rest takes about 2 s
readonly SERVER_GRACE_SECONDS=6
readonly MOONCAKE_GRACE_SECONDS=2
readonly GPU_MEMORY_UTILIZATION_DEFAULT=0.85

server_pid=
master_pid=
segment_pid=
watch_pid=

log() {
    echo "[entrypoint $(date -u +%H:%M:%S)] $*"
}

detect_roce_gid_index() {
    # Print the RoCE v2 GID index NCCL's IB transport and DeepEP's GIN need, read from the GID tables under $1
    # (default /sys/class/infiniband). Per Ethernet port: the first RoCE v2 entry with an IPv4-mapped GID
    # (::ffff:a.b.c.d, spheron-b300: 4); a port without one gives its first RoCE v2 entry that is neither link-local
    # (fe80::) nor all zero (netpreme-0: 3, a global IPv6 address). The index most ports agree on when they differ,
    # the smallest of them on a tie.
    # Prints nothing on a host without RoCE ports (InfiniBand only, or no RDMA NIC), where NCCL's default holds.
    # Only the index goes to stdout, so the caller can capture it; the log lines go to stderr.
    local root=${1:-/sys/class/infiniband}
    local port index gid kind picked fallback
    local -A map_counts=()
    for port in "$root"/*/ports/*; do
        [ "$(cat "$port/link_layer" 2>/dev/null)" = Ethernet ] || continue
        picked=
        fallback=
        for index in $(ls "$port/gids" 2>/dev/null | sort -n); do
            gid=$(cat "$port/gids/$index" 2>/dev/null) || continue
            kind=$(cat "$port/gid_attrs/types/$index" 2>/dev/null) || continue
            [ "$kind" = "RoCE v2" ] || continue
            if [[ "$gid" == 0000:0000:0000:0000:0000:ffff:* ]]; then
                picked=$index
                break
            fi
            if [ -z "$fallback" ] && [[ "$gid" != fe80:* ]] && [ "$gid" != 0000:0000:0000:0000:0000:0000:0000:0000 ]; then
                fallback=$index
            fi
        done
        picked=${picked:-$fallback}
        [ -n "$picked" ] || continue
        log "RoCE v2 GID of ${port#"$root"/}: index $picked ($(cat "$port/gids/$picked"))" >&2
        map_counts[$picked]=$(( ${map_counts[$picked]:-0} + 1 ))
    done
    local best= best_count=0
    for index in "${!map_counts[@]}"; do
        # the most ports; on a tie the smallest index, so the pick does not hang on the array's order
        if [ "${map_counts[$index]}" -gt "$best_count" ] || { [ "${map_counts[$index]}" -eq "$best_count" ] && [ "$index" -lt "$best" ]; }; then
            best=$index
            best_count=${map_counts[$index]}
        fi
    done
    if [ -n "$best" ]; then
        echo "$best"
    fi
}

resolve_nccl_ib_gid_index() {
    # NCCL_IB_GID_INDEX=auto (the B300 image's ENV): the index differs between hosts (3 on netpreme-0, 4 on
    # spheron-b300) and a wrong one fails DeepEP's GIN at start, so it is read from the host's GID tables under $1;
    # a number set with `docker run -e` is kept as given. A detected value that is not a number is not set.
    local gid_index
    if [ "${NCCL_IB_GID_INDEX:-}" = auto ]; then
        gid_index=$(detect_roce_gid_index "${1:-}")
        if [[ "$gid_index" =~ ^[0-9]+$ ]]; then
            export NCCL_IB_GID_INDEX=$gid_index
            log "NCCL_IB_GID_INDEX=$gid_index (detected)"
        elif [ -n "$gid_index" ]; then
            unset NCCL_IB_GID_INDEX
            log "WARNING: the RoCE GID detection gave '${gid_index//$'\n'/ }', not a number; NCCL_IB_GID_INDEX left to NCCL's default (set -e NCCL_IB_GID_INDEX=<n>)"
        else
            unset NCCL_IB_GID_INDEX
            log "no RoCE v2 GID on this host; NCCL_IB_GID_INDEX left to NCCL's default"
        fi
    elif [ -n "${NCCL_IB_GID_INDEX:-}" ]; then
        log "NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX (as set)"
    fi
}

is_port_open() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

stop_group() {
    # $1 process group, $2 seconds before SIGKILL
    local pgid=$1 grace=$2
    [ -n "$pgid" ] || return 0
    kill -TERM -- "-$pgid" 2>/dev/null || return 0
    for _ in $(seq $((grace * 5))); do
        kill -0 -- "-$pgid" 2>/dev/null || return 0
        sleep 0.2
    done
    kill -KILL -- "-$pgid" 2>/dev/null
}

shutdown() {
    local rc=$1
    trap '' TERM INT
    log "stopping (rc $rc)"
    # what the ranks hold right now is theirs; record it before they go
    python "$SHM_GUARD" sample --seen "$STATE_DIR/shm_seen.txt"
    stop_group "$server_pid" $SERVER_GRACE_SECONDS
    stop_group "$segment_pid" $MOONCAKE_GRACE_SECONDS
    stop_group "$master_pid" $MOONCAKE_GRACE_SECONDS
    [ -n "$watch_pid" ] && kill -KILL "$watch_pid" 2>/dev/null
    wait 2>/dev/null
    python "$SHM_GUARD" cleanup --snapshot "$STATE_DIR/shm_before.txt" --seen "$STATE_DIR/shm_seen.txt"
    log "stopped"
    exit "$rc"
}

start_mooncake() {
    # $1 name, $2 start script; sets <name>_pid. The process leads a group of its own, so its stop
    # reaches all of it, and stays a child of this shell, so `wait -n` sees it exit.
    setsid "$MOONCAKE_SCRIPTS/$2" > "$LOG_DIR/mooncake_$1.log" 2>&1 < /dev/null &
    printf -v "$1_pid" '%s' "$!"
}

fail_start() {
    log "$1"
    for name in master segment; do
        [ -f "$LOG_DIR/mooncake_$name.log" ] && { echo "--- mooncake_$name.log"; tail -20 "$LOG_DIR/mooncake_$name.log"; }
    done
    shutdown 1
}

if [ $# -eq 0 ]; then
    log "no command: the image's CMD is the server launch"
    exit 2
fi
for name in DEEPINFER_ROOT DEEPINFER_HF_MODEL_DIR DEEPINFER_SERVER_API_KEY_FILE DEEPINFER_SERVER_LOG_DIR \
    DEEPINFER_SERVER_DEPLOYMENT MOONCAKE_LOG_DIR MOONCAKE_SEGMENT_SIZE; do
    if [ -z "${!name:-}" ]; then
        log "ENV $name is empty; the image sets it (render.py)"
        exit 2
    fi
done
# the layout profile: one ENV picks the two instance sizes (the CMD names neither), another the memory share
case "${DEEPINFER_SERVER_LAYOUT:-}" in
p3d5) list_layout=(--prompt-dp-size 3 --dp-size 5) ;;  # prompt EP3DP3 on GPUs 0-2, completion EP5DP5 on GPUs 3-7
p2d6) list_layout=(--prompt-dp-size 2 --dp-size 6) ;;  # prompt EP2DP2 on GPUs 0-1, completion EP6DP6 on GPUs 2-7
p4d4) list_layout=(--prompt-dp-size 4 --dp-size 4) ;;  # prompt EP4DP4 on GPUs 0-3, completion EP4DP4 on GPUs 4-7
*)
    log "DEEPINFER_SERVER_LAYOUT='${DEEPINFER_SERVER_LAYOUT:-}' is not a layout of this image: use p3d5 (3P+5D, the default), p2d6 (2P+6D) or p4d4 (4P+4D)"
    exit 2
    ;;
esac
gpu_memory_utilization=${DEEPINFER_SERVER_GPU_MEMORY_UTILIZATION:-$GPU_MEMORY_UTILIZATION_DEFAULT}
if ! [[ "$gpu_memory_utilization" =~ ^(0?\.[0-9]*[1-9][0-9]*|1(\.0*)?)$ ]]; then
    log "DEEPINFER_SERVER_GPU_MEMORY_UTILIZATION='$gpu_memory_utilization' is not a share in (0, 1]"
    exit 2
fi
for arg in "$@"; do
    case "$arg" in
    --dp-size | --dp-size=* | --prompt-dp-size | --prompt-dp-size=* | --deployment | --deployment=*)
        log "the command names $arg; the layout comes from DEEPINFER_SERVER_LAYOUT, so leave it out"
        exit 2
        ;;
    --gpu-memory-utilization | --gpu-memory-utilization=*)
        log "the command names $arg; the share comes from DEEPINFER_SERVER_GPU_MEMORY_UTILIZATION, so leave it out"
        exit 2
        ;;
    esac
done
list_appended=("${list_layout[@]}"
    --deployment "$DEEPINFER_SERVER_DEPLOYMENT-$DEEPINFER_SERVER_LAYOUT"
    --gpu-memory-utilization "$gpu_memory_utilization")
# NCCL_IB_GID_INDEX=auto (the B300 image's ENV): the index differs between hosts (3 on netpreme-0, 4 on spheron-b300)
# and a wrong one fails DeepEP's GIN at start, so it is read from the host's GID tables; a number is kept as given
resolve_nccl_ib_gid_index
for path in "$DEEPINFER_HF_MODEL_DIR" "$DEEPINFER_SERVER_API_KEY_FILE"; do
    if ! [ -e "$path" ]; then
        log "$path is missing; mount it read-only at the same path"
        exit 1
    fi
done
# The Engram peer table reads its rows from the checkpoint: the model directory of this run unless
# DEEPINFER_ENGRAM_HF_DIR is set, so a run that mounts the weights elsewhere (-e DEEPINFER_HF_MODEL_DIR) needs nothing more
# on as DeepInfer reads it (environ.py: 1 or true, any case); anything else DeepInfer refuses or reads as off
engram_peer_table=${DEEPINFER_ENGRAM_PEER_TABLE:-0}
if [ "${engram_peer_table,,}" = 1 ] || [ "${engram_peer_table,,}" = true ]; then
    export DEEPINFER_ENGRAM_HF_DIR=${DEEPINFER_ENGRAM_HF_DIR:-$DEEPINFER_HF_MODEL_DIR}
    if ! [ -d "$DEEPINFER_ENGRAM_HF_DIR" ]; then
        log "DEEPINFER_ENGRAM_HF_DIR=$DEEPINFER_ENGRAM_HF_DIR is missing; mount the weights there or set it"
        exit 1
    fi
    log "Engram peer table over ${DEEPINFER_ENGRAM_PEER_GPUS:-8} GPUs, rows from $DEEPINFER_ENGRAM_HF_DIR"
fi
mkdir -p "$LOG_DIR" "$MOONCAKE_LOG_DIR" "$STATE_DIR"

# With --network host the node's own Mooncake or server may hold these ports; the engine would then
# join that master instead of this container's, so refuse instead.
for port in "${LIST_PORTS[@]}"; do
    if is_port_open "$port"; then
        log "port $port is taken; stop the service holding it (the native server and its Mooncake master and segment) first"
        exit 1
    fi
done
python "$SHM_GUARD" preflight --min-gb $SHM_MIN_GB || exit 1
python "$SHM_GUARD" snapshot --out "$STATE_DIR/shm_before.txt"
: > "$STATE_DIR/shm_seen.txt"
trap 'shutdown 143' TERM
trap 'shutdown 130' INT

start_mooncake master start_mooncake_master.sh
for _ in $(seq 60); do
    is_port_open 50151 && is_port_open 8180 && break
    kill -0 "$master_pid" 2>/dev/null || fail_start "the Mooncake master exited at start"
    sleep 1
done
is_port_open 50151 && is_port_open 8180 || fail_start "the Mooncake master did not open ports 50151 and 8180 in 60 s"
sleep 3
log "Mooncake master up (pid $master_pid)"

start_mooncake segment start_mooncake_segment.sh
sleep 5
kill -0 "$segment_pid" 2>/dev/null || fail_start "the Mooncake segment exited at start"
log "Mooncake segment of $MOONCAKE_SEGMENT_SIZE up (pid $segment_pid)"

python "$SHM_GUARD" watch --seen "$STATE_DIR/shm_seen.txt" --interval 10 &
watch_pid=$!

log "layout $DEEPINFER_SERVER_LAYOUT; starting: $* ${list_appended[*]}"
setsid "$@" "${list_appended[@]}" < /dev/null &
server_pid=$!

wait -n "$server_pid" "$master_pid" "$segment_pid"
rc=$?
for name in server master segment; do
    pid_var="${name}_pid"
    kill -0 "${!pid_var}" 2>/dev/null || log "the $name (pid ${!pid_var}) exited"
done
[ "$rc" -eq 0 ] && rc=1
shutdown "$rc"
