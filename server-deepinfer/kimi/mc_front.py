"""MarsCompute Kimi front entry point, installed next to mc_compat.py."""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("K3_RECIPE", "/k3_recipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepinfer_server.fleet_holds import HeldInference
import mc_compat


def app_from_env():
    def secret(name):
        path = os.environ.get(name)
        return Path(path).read_text().strip() if path else None

    return HeldInference(mc_compat.app_from_env(), secret("FLEET_ENGINE_KEY_FILE"),
                         secret("FLEET_HOLD_DECISION_KEY_FILE"))


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(app_from_env(), host=os.environ.get("FRONT_HOST", "127.0.0.1"),
                port=int(os.environ.get("FRONT_PORT", "30080")), log_level="info", timeout_keep_alive=14400)
