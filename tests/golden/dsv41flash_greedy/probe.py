"""Send each prompt of prompts.jsonl alone to a chat endpoint, greedy, thinking off, 256 tokens, and write prompt id + output.

    ENGINE_API_KEY=<key> M1_BASE=http://127.0.0.1:8100 python probe.py prompts.jsonl out.jsonl
"""

import json
import os
import sys
import urllib.request

BASE = os.environ.get("M1_BASE", "http://127.0.0.1:8100")
KEY = os.environ["ENGINE_API_KEY"]
MODEL = os.environ.get("MODEL_ID", "deepseek-v4.1-flash-1017-di")


def main() -> None:
    with open(sys.argv[2], "w") as out:
        for line in open(sys.argv[1]):
            record = json.loads(line)
            body = {"model": MODEL, "messages": record["messages"], "temperature": 0, "max_tokens": 256, "thinking": {"type": "disabled"}}
            request = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as response:
                reply = json.loads(response.read())
            message = reply["choices"][0]["message"]
            out.write(json.dumps({"id": record["id"], "prompt_tokens": reply["usage"]["prompt_tokens"],
                                  "content": message.get("content"), "reasoning_content": message.get("reasoning_content"),
                                  "finish_reason": reply["choices"][0]["finish_reason"]}, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
