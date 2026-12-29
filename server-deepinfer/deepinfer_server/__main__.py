import argparse
import json
import os
import socket
import subprocess
import logging
from pathlib import Path
import uvicorn
from deepseek_recipe import Tokenizer
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import WarmupConfig
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.front_host import FrontHost
from deepinfer_server.front_link import LOGGER_NAME as FRONT_LOGGER_NAME
from deepinfer_server.front_process import KEEP_ALIVE_SECONDS
from deepinfer_server.front_process import FrontSettings
from deepinfer_server.front_process import open_logs
from deepinfer_server.front_process import serve_front
from deepinfer_server.output_schema import OutputSchema
from deepinfer_server.prefill_balance import PrefillBalancer
from deepinfer_server.preparation import PreparationPool
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig
from deepinfer_server.uploads import read_in_large_pieces

# DeepSeek-V4.1-Flash-1017's context window; the deepinfer backend serves --max-model-len of it
MODEL_CONTEXT_WINDOW = 1048576
CONTEXT_LIMIT_DEFAULT = MODEL_CONTEXT_WINDOW
# half the window; raising it needs the GPU memory of a longer KV cache, so it is not raised blindly
MAX_MODEL_LEN_DEFAULT = 524288
START_LOGGER_NAME = "deepinfer_server.start"
WARMUP_PREFILL_LENGTHS_DEFAULT = "4096,16384,32768,65536,100000,160000"
HEARTBEAT_SECONDS_DEFAULT = 15.0
PREPARE_THREADS_DEFAULT = 16
# deepseek-recipe's bundled V4.1 tokenizer: the checkpoint's own file spells the image token differently
TOKENIZER_DEFAULT = Path(__file__).resolve().parents[2] / "static" / "tokenizers" / "v41" / "tokenizer.json"


class ServiceInfo:
    """Facts about the deployment that GET /info reports."""

    @staticmethod
    def git_commit(checkout: Path | None) -> str | None:
        """The commit a checkout is at, suffixed -dirty when it has uncommitted changes, or None without one."""
        if checkout is None:
            return None
        head = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not head:
            return None
        status = subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return f"{head}-dirty" if status else head


def main() -> None:
    """Parse the command line and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Chat Completions, Responses and Messages over DeepInfer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--served-model-name", default="deepseek-v4.1-flash-1017-di")
    parser.add_argument("--model-alias", action="append", default=["deepseek-flash", "DeepSeek-V4.1-Flash", "deepseek-v4.1-flash-1017"])
    parser.add_argument("--api-key-file", type=Path, help="a file holding the bearer key; omitted, any request is accepted")
    parser.add_argument(
        "--hold-decision-key-file",
        type=Path,
        help=(
            "a file holding the key that decides held requests (POST /v1/holds/{id}), kept by the admitting gateway "
            "alone; omitted, a request sent with x-hold-id is refused"
        ),
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=15.0,
        help="how long a held request waits for its decision, and a decision for its request",
    )
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DEFAULT)
    parser.add_argument(
        "--context-limit",
        type=int,
        help=(
            "the tokens a request's prompt plus output may reach, reported as context_limit on /info; "
            f"--max-model-len with the deepinfer backend ({MAX_MODEL_LEN_DEFAULT:,} by default), "
            f"else the model's window of {MODEL_CONTEXT_WINDOW:,}"
        ),
    )
    parser.add_argument("--heartbeat-seconds", type=float, default=HEARTBEAT_SECONDS_DEFAULT)
    parser.add_argument("--deployment", default="dev", help="the image tag or build named in the access log")
    parser.add_argument("--access-log", type=Path, required=True, help="JSON lines, one per request")
    parser.add_argument("--backend", choices=["mock", "deepinfer"], default="mock")
    parser.add_argument("--deepinfer-root", type=Path, help="the DeepInfer checkout")
    parser.add_argument("--model-path", type=Path, help="the checkpoint directory")
    parser.add_argument("--dp-size", type=int, default=8, help="data-parallel ranks, equal to the EP size; the completion instance's with --pd")
    parser.add_argument("--prompt-dp-size", type=int, help="the prompt instance's ranks with --pd (default: --dp-size), e.g. 3 for 3P+5D")
    parser.add_argument("--pd", action="store_true", help="prefill on GPUs [0, prompt) and decode on the next dp, KV over Mooncake")
    parser.add_argument("--pd-transport", choices=["nvlink_intra", "rdma", "tcp"], default="nvlink_intra")
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=MAX_MODEL_LEN_DEFAULT,
        help=(
            f"the engine's longest prompt plus output, and the service's context limit unless --context-limit is set; "
            f"default {MAX_MODEL_LEN_DEFAULT:,}, half the model's {MODEL_CONTEXT_WINDOW:,}-token window, "
            "so requests past it are refused; a longer one needs the GPU memory for its KV cache"
        ),
    )
    parser.add_argument("--max-num-seqs", type=int, default=64, help="running requests per rank")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384, help="tokens per prefill step")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--warmup-prefill-lengths",
        default=WARMUP_PREFILL_LENGTHS_DEFAULT,
        help="prompt lengths the deepinfer backend prefills on every prompt rank before /health reports ok",
    )
    parser.add_argument("--warmup-decode-batch", type=int, help="requests per decode rank of the warm-up's decode wave; --max-num-seqs by default")
    parser.add_argument(
        "--serve-images",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("DEEPINFER_SERVER_SERVE_IMAGES") == "1",
        help="send image inputs to the prompt ranks' vision encoder (default: DEEPINFER_SERVER_SERVE_IMAGES=1); off, image requests get a 400",
    )
    parser.add_argument(
        "--prefill-balance",
        choices=list(DeepInferBackend.LIST_PREFILL_BALANCES),
        default=os.environ.get("DEEPINFER_SERVER_PREFILL_BALANCE", "requests"),
        help=(
            "with --pd, the prompt rank a request goes to: the fewest prefills in flight (requests, the default), or "
            "the fewest prompt tokens left to compute, its cache hit estimated from the prompts already sent "
            "(tokens); default from DEEPINFER_SERVER_PREFILL_BALANCE"
        ),
    )
    parser.add_argument(
        "--prefill-affinity-slack-tokens",
        type=int,
        default=int(
            os.environ.get(
                "DEEPINFER_SERVER_PREFILL_AFFINITY_SLACK_TOKENS",
                PrefillBalancer.AFFINITY_SLACK_TOKENS_DEFAULT,
            )
        ),
        help=(
            "with --prefill-balance tokens, a request continuing a prompt goes back to the prompt rank that prefilled "
            "it unless that rank has more than this many prompt tokens to compute beyond the least loaded rank; "
            f"-1 turns the affinity off (default {PrefillBalancer.AFFINITY_SLACK_TOKENS_DEFAULT}, or "
            "DEEPINFER_SERVER_PREFILL_AFFINITY_SLACK_TOKENS)"
        ),
    )
    parser.add_argument(
        "--prepare-processes",
        type=int,
        default=int(os.environ.get("DEEPINFER_SERVER_PREPARE_PROCESSES", "0")),
        help=(
            "prepare requests (parse, render, encode, resolve images) in this many processes instead of the serving "
            "one, whose interpreter lock then stays with the answers; 0 (the default) prepares in the serving process; "
            "default from DEEPINFER_SERVER_PREPARE_PROCESSES"
        ),
    )
    parser.add_argument(
        "--prepare-threads",
        type=int,
        default=int(os.environ.get("DEEPINFER_SERVER_PREPARE_THREADS", str(PREPARE_THREADS_DEFAULT))),
        help=(
            "the tokenizer's threads in each preparation process, where its own default is one per CPU "
            f"(default {PREPARE_THREADS_DEFAULT}, or DEEPINFER_SERVER_PREPARE_THREADS)"
        ),
    )
    parser.add_argument(
        "--front-processes",
        type=int,
        default=int(os.environ.get("DEEPINFER_SERVER_FRONT_PROCESSES", "0")),
        help=(
            "with --backend deepinfer, take, prepare and answer the requests in this many processes that share the port, "
            "each with an event loop and an interpreter lock of its own; this process then keeps the engine and chooses "
            "the ranks; the --prepare-processes are divided among them, rounded up; 0 (the default) does it all in one "
            "process; default from DEEPINFER_SERVER_FRONT_PROCESSES"
        ),
    )
    parser.add_argument("--skip-warmup", action="store_true", help="report ready as soon as the engine is up, without the warm-up")
    parser.add_argument("--mock-token-interval", type=float, default=0.0, help="seconds the mock waits before each token")
    parser.add_argument(
        "--reasoning-content-behavior",
        choices=list(Service.MAP_REASONING_CONTENT_BEHAVIORS),
        default="reject",
        help=(
            "on Chat Completions, a thinking-mode assistant turn without reasoning_content: reject (the default) "
            "answers 400 where DeepSeek's API does (after the last user message, with tool calls or tools); "
            "fill_empty fills it with an empty string. Responses and Messages always fill"
        ),
    )
    args = parser.parse_args()
    if args.prepare_processes < 0 or args.prepare_threads < 1:
        parser.error("--prepare-processes must be at least 0 and --prepare-threads at least 1")
    if args.front_processes < 0 or (args.front_processes and args.backend != "deepinfer"):
        parser.error("--front-processes must be at least 0, and needs --backend deepinfer")

    open_logs(args.access_log)
    engine_logger = logging.getLogger(DeepInferBackend.LOGGER_NAME)

    if args.context_limit is None:
        args.context_limit = args.max_model_len if args.backend == "deepinfer" else CONTEXT_LIMIT_DEFAULT
    start_logger = logging.getLogger(START_LOGGER_NAME)
    start_logger.setLevel(logging.INFO)
    start_logger.addHandler(logging.StreamHandler())
    start_logger.propagate = False
    start_logger.info(
        f"context limit {args.context_limit} tokens per request, prompt plus output, of the model's {MODEL_CONTEXT_WINDOW}-token window"
        + (f" (engine --max-model-len {args.max_model_len})" if args.backend == "deepinfer" else "")
    )
    engine_logger.info(
        json.dumps(
            {
                "start": {
                    "backend": args.backend,
                    "context_limit": args.context_limit,
                    "model_context_window": MODEL_CONTEXT_WINDOW,
                    "max_model_len": args.max_model_len if args.backend == "deepinfer" else None,
                    "reasoning_content_behavior": args.reasoning_content_behavior,
                }
            }
        )
    )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    api_key = args.api_key_file.read_text().strip() if args.api_key_file else None
    hold_decision_key = args.hold_decision_key_file.read_text().strip() if args.hold_decision_key_file else None
    if hold_decision_key is not None and (not hold_decision_key or hold_decision_key == api_key):
        parser.error("--hold-decision-key-file must hold a key of its own, not empty and not the API key")
    if not 0 < args.hold_seconds <= 300:
        parser.error("--hold-seconds must be more than 0 and at most 300")
    config = ServiceConfig(
        served_model_name=args.served_model_name,
        list_model_aliases=args.model_alias,
        api_key=api_key,
        context_limit=args.context_limit,
        heartbeat_seconds=args.heartbeat_seconds,
        deployment=args.deployment,
        reasoning_content_behavior=args.reasoning_content_behavior,
        hold_decision_key=hold_decision_key,
        hold_seconds=args.hold_seconds,
        map_info={
            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepinfer_commit": ServiceInfo.git_commit(args.deepinfer_root),
            "recipe_commit": ServiceInfo.git_commit(Path(__file__).resolve().parents[2]),
            "context_limit": args.context_limit,
            "model_context_window": MODEL_CONTEXT_WINDOW,
            "reasoning_content_behavior": args.reasoning_content_behavior,
            "holds_requests": hold_decision_key is not None,
            "serves_images": args.serve_images if args.backend == "deepinfer" else True,
            "max_running_requests": args.max_num_seqs * args.dp_size if args.backend == "deepinfer" else None,
            "layout": (f"{args.prompt_dp_size or args.dp_size}P+{args.dp_size}D" if args.pd else f"EP{args.dp_size}DP{args.dp_size}") if args.backend == "deepinfer" else None,
            "prefix_cache": os.environ.get("DEEPINFER_MOONCAKE_PREFIX_CACHE") == "1",
            "decode_writeback": os.environ.get("DEEPINFER_MOONCAKE_PREFIX_CACHE") == "1" and os.environ.get("DEEPINFER_MOONCAKE_DECODE_WRITEBACK") == "1",
            "swa_replay": os.environ.get("DEEPINFER_MOONCAKE_PREFIX_CACHE") == "1" and os.environ.get("DEEPINFER_MOONCAKE_SWA_REPLAY") == "1",
        },
    )
    listener = None
    if args.front_processes:
        # before the engine, which takes minutes to start: a port that is taken is known now
        family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
        listener = socket.create_server((args.host, args.port), family=family, backlog=2048)
    if args.backend == "deepinfer":
        eos_token_id = json.loads((args.model_path / "config.json").read_text())["eos_token_id"]
        list_thinking_end_ids = tokenizer.encode("</think>")
        backend = DeepInferBackend(
            RankConfig(
                deepinfer_root=str(args.deepinfer_root),
                model_path=str(args.model_path),
                dp_size=args.dp_size,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                pd_transport=args.pd_transport,
                is_fronted=bool(args.front_processes),
            ),
            eos_token_id=eos_token_id,
            list_thinking_end_ids=list_thinking_end_ids,
            is_pd=args.pd,
            prompt_dp_size=args.prompt_dp_size,
            is_serving_images=args.serve_images,
            prefill_balance=args.prefill_balance,
            prefill_affinity_slack_tokens=None if args.prefill_affinity_slack_tokens < 0 else args.prefill_affinity_slack_tokens,
            warmup=None
            if args.skip_warmup
            else WarmupConfig(
                list_prefill_lengths=[int(length) for length in args.warmup_prefill_lengths.split(",") if length],
                decode_batch=args.warmup_decode_batch or args.max_num_seqs,
            ),
        )
        if args.front_processes:
            serve_with_fronts(args, config, backend, eos_token_id, list_thinking_end_ids, listener)
            return
        backend.start()
    else:
        backend = MockBackend(
            tokenizer=tokenizer,
            token_interval_seconds=args.mock_token_interval,
        )
    OutputSchema.preload()
    service = Service(
        config=config,
        backend=backend,
        tokenizer=tokenizer,
    )
    if args.prepare_processes:
        # up long before the engine is ready; a request that no process can take is prepared in this one
        service.prepare_in(
            PreparationPool(
                service.preparation_config(),
                args.tokenizer,
                num_processes=args.prepare_processes,
                num_threads=args.prepare_threads,
            )
        )
    read_in_large_pieces()
    uvicorn.run(
        service.build_app(),
        host=args.host,
        port=args.port,
        timeout_keep_alive=KEEP_ALIVE_SECONDS,
    )


def serve_with_fronts(
    args: argparse.Namespace,
    config: ServiceConfig,
    backend: DeepInferBackend,
    eos_token_id: int,
    list_thinking_end_ids: list[int],
    listener: socket.socket,
) -> None:
    """Start the engine here and serve its requests from `--front-processes` processes, until interrupted."""
    front_logger = logging.getLogger(FRONT_LOGGER_NAME)
    front_logger.setLevel(logging.INFO)
    front_logger.addHandler(logging.StreamHandler())
    front_logger.propagate = False
    host = FrontHost(
        backend=backend,
        listener=listener,
        num_fronts=args.front_processes,
        target=serve_front,
        settings=FrontSettings(
            config=config,
            tokenizer_path=args.tokenizer,
            access_log=args.access_log,
            eos_token_id=eos_token_id,
            list_thinking_end_ids=list_thinking_end_ids,
            is_pd=args.pd,
            num_fronts=args.front_processes,
            prepare_processes=-(-args.prepare_processes // args.front_processes),
            prepare_threads=args.prepare_threads,
        ),
        max_holds=Service.MAX_HOLDS,
    )
    backend.start()
    host.run()


if __name__ == "__main__":
    main()
