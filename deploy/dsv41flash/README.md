# DeepSeek-V4.1-Flash-1017 image

The build files of the DeepInfer serving image for DeepSeek-V4.1-Flash-1017 on one 8-GPU node, shared by the
B300 and B200 deployments. `common.env` holds every variable both bake, `b300.env` and `b200.env` what only
one sets, and `render.py` writes a node's Dockerfile from `Dockerfile.in` with that node's paths.

## Build

Render the Dockerfile with the paths the node's checkouts and environments live at; the image keeps them at
the same paths:

```sh
python render.py --hardware b300 \
    --env-prefix /path/to/envs/deepinfer \
    --mooncake-prefix /path/to/envs/mooncake-cuda13 \
    --deepinfer-root /path/to/deepinfer \
    --recipe-root /path/to/deepseek-recipe \
    --model-dir /path/to/DeepSeek-V4.1-Flash-1017 \
    --key-file /path/to/secrets/engine_api_key \
    --deployment deepinfer-<commit>+recipe-<commit> \
    --out context/Dockerfile
```

Each node assembles the build context itself:

- `Dockerfile` (rendered), `entrypoint.sh` and `shm_guard.py` at the top;
- under `root/`, at their node paths: the conda env (`--env-prefix`), the Mooncake build (`--mooncake-prefix`),
  the DeepInfer checkout with its in-place build, `deepinfer/_so` a real directory, not a symlink
  (`--deepinfer-root`), and the recipe's `server-deepinfer/` and `static/tokenizers/` (`--recipe-root`);
- no `.git`, no bytecode caches, and nothing of gwatch: the package, its wheel and its skills never go into
  an image, and the build fails when the env can import gwatch.

Then `docker build` the context. The weights and the API key stay out of the image and are mounted at run time.

## Run

`docker run` adds only the GPUs, the two read-only mounts, the options DeepEP and NVSHMEM need, and at most the
layout profile; every other setting is an ENV of the image. Stop whatever holds ports 8100, 50151, 8180, 9103
and 50152 on the node first.

```sh
docker run -d --name dsv41flash --gpus all --network host --ipc host --privileged --ulimit memlock=-1 \
    -v /path/to/DeepSeek-V4.1-Flash-1017:/path/to/DeepSeek-V4.1-Flash-1017:ro \
    -v /path/to/secrets:/path/to/secrets:ro \
    <image>
```

On a node whose Docker selects GPUs through CDI (`--gpus all` fails with "could not select device driver"), write
`--device nvidia.com/gpu=all` instead of `--gpus all`.

The default layout is 3P+5D; `-e DEEPINFER_SERVER_LAYOUT=p2d6` switches to 2P+6D and `p4d4` to 4P+4D. With
4P+4D each completion GPU holds 97 expert slots instead of 77 (385 rounded up to a multiple of 4), so its KV
pool is smaller than under 3P+5D:

```sh
docker run -d --name dsv41flash --gpus all --network host --ipc host --privileged --ulimit memlock=-1 \
    -e DEEPINFER_SERVER_LAYOUT=p2d6 \
    -v /path/to/DeepSeek-V4.1-Flash-1017:/path/to/DeepSeek-V4.1-Flash-1017:ro \
    -v /path/to/secrets:/path/to/secrets:ro \
    <image>
```

On B300 the entrypoint reads the RoCE v2 GID index DeepEP's GIN needs from the host's GID tables
(`NCCL_IB_GID_INDEX=auto`; it logs the index it picked). Where it picks the wrong one, set the number:
`-e NCCL_IB_GID_INDEX=<n>`. The Engram tables sit on the GPUs (peer table, read over NVLink) on both hardwares; their rows come from the run's
model directory (`DEEPINFER_HF_MODEL_DIR`), or from `-e DEEPINFER_ENGRAM_HF_DIR=<dir>` when set.
`-e DEEPINFER_ENGRAM_PEER_TABLE=0` turns the peer table off (Engram then goes over DeepEP's GIN and the NIC); DeepInfer
takes `0`/`1`/`false`/`true` in any case and refuses other values such as `yes`.

On a VM whose GPUs report `numa_node` -1, the engine refuses to bind CPUs ("NUMA metadata is unavailable"); bind a
file holding the node over each GPU's `numa_node`, as spheron-b300 does:
`--mount type=bind,source=<file with 0>,target=/sys/bus/pci/devices/<bus>/numa_node,readonly` per GPU.

The service is ready when `curl http://127.0.0.1:8100/health` returns 200. Stop it with
`docker stop -t 60 dsv41flash`: the entrypoint then stops the server and Mooncake and unlinks the `/dev/shm`
names they left, which takes longer than the default 10 s. The entrypoint itself takes about 9 s; on a B200 with
confidential computing on, the container then took another 21 s to release GPU memory, so 60 s leaves margin. `docker kill` and `docker rm -f` skip that cleanup.

## Candidate images: no runtime JIT

A serving engine compiles no kernel at run time: every DeepGEMM, TileLang, Triton and flash_attn CuTe kernel it
can launch, and every CUDA driver translation, is already in the image's JIT cache. DeepInfer's runtime JIT guard
(`DEEPINFER_RUNTIME_JIT`) reports a miss: `log` compiles it and logs a `RUNTIME_JIT <backend> <kernel>` line, `error`
refuses it. Without the variable the engine compiles silently, as images built from `Dockerfile.in` alone do.

A candidate (a new recipe or DeepInfer commit for the live engine) is therefore built as layers on the current
no-runtime-JIT production image, the one that holds the guard and the full cache, never on an image without them:

1. `FROM` that image and add only the changed files. Never write, replace or delete a file of the JIT cache in the
   layer: whatever is in the cache was accepted as it is.
2. Say in the candidate's notes which of two cases it is, with the file-by-file content diff against its base:
   - **no kernel change**: only code that imports nothing that launches kernels (the server, the tokenizer, the
     preparation and front processes). The candidate is then complete;
   - **kernel change**: a kernel's source, arguments or constexprs, a new kernel, or engine code that changes which
     kernels or shapes run (`@triton.jit`, `T.prim_func`, CuTe DSL, DeepGEMM calls, a new sampling or attention
     path). Before it serves, start the candidate offline with `DEEPINFER_RUNTIME_JIT=log`, run the traffic that
     reaches the change (the warm-up already compiles kernels whose new branches are runtime values), and commit
     the cache it added as one more layer. Then accept it with `DEEPINFER_RUNTIME_JIT=error`: no `RUNTIME_JIT` line,
     and the cache's files and their sha256 unchanged by serving.
3. The CUDA driver cache is keyed by the driver version: when the change makes the engine load a CUDA module it did
   not load before, warm that cache on the serving node's driver and commit it as well.
4. Serve with `DEEPINFER_RUNTIME_JIT=log` and alert on any new `RUNTIME_JIT` line or new CUDA cache file. A line
   means the cache misses a kernel: add it the same way, as a new candidate.
