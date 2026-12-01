import argparse
import logging
from pathlib import Path
import uvicorn
from deepseek_recipe import Tokenizer
from deepinfer_server.backend import MockBackend
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig

CONTEXT_LIMIT_DEFAULT = 1048576
HEARTBEAT_SECONDS_DEFAULT = 15.0
# deepseek-recipe's bundled V4.1 tokenizer: the checkpoint's own file spells the image token differently
TOKENIZER_DEFAULT = Path(__file__).resolve().parents[2] / "static" / "tokenizers" / "v41" / "tokenizer.json"


def main() -> None:
    """Parse the command line and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Chat Completions, Responses and Messages over DeepInfer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--served-model-name", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--model-alias", action="append", default=["deepseek-flash", "DeepSeek-V4.1-Flash"])
    parser.add_argument("--api-key-file", type=Path, help="a file holding the bearer key; omitted, any request is accepted")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DEFAULT)
    parser.add_argument("--context-limit", type=int, default=CONTEXT_LIMIT_DEFAULT)
    parser.add_argument("--heartbeat-seconds", type=float, default=HEARTBEAT_SECONDS_DEFAULT)
    parser.add_argument("--deployment", default="dev", help="the image tag or build named in the access log")
    parser.add_argument("--access-log", type=Path, required=True, help="JSON lines, one per request")
    parser.add_argument("--backend", choices=["mock"], default="mock")
    parser.add_argument("--mock-token-interval", type=float, default=0.0, help="seconds the mock waits before each token")
    args = parser.parse_args()

    access_logger = logging.getLogger(Service.LOGGER_NAME)
    access_logger.setLevel(logging.INFO)
    access_logger.addHandler(logging.FileHandler(args.access_log))
    access_logger.propagate = False

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    api_key = args.api_key_file.read_text().strip() if args.api_key_file else None
    config = ServiceConfig(
        served_model_name=args.served_model_name,
        list_model_aliases=args.model_alias,
        api_key=api_key,
        context_limit=args.context_limit,
        heartbeat_seconds=args.heartbeat_seconds,
        deployment=args.deployment,
    )
    service = Service(
        config=config,
        backend=MockBackend(
            tokenizer=tokenizer,
            token_interval_seconds=args.mock_token_interval,
        ),
        tokenizer=tokenizer,
    )
    uvicorn.run(
        service.build_app(),
        host=args.host,
        port=args.port,
        timeout_keep_alive=75,
    )


if __name__ == "__main__":
    main()
