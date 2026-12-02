"""Deterministic greedy-comparison prompts for B300 vs B200: 10 short questions and 10 long (~8k token) prompts.

    python prompts.py > prompts.jsonl

Uses only the standard library, so both machines build the same prompts byte for byte.
"""

import json
import random

LIST_SHORT = [
    "What is the capital of Australia? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain the difference between TCP and UDP in three bullet points.",
    "Translate into French: The weather is nice today and we are going to the park.",
    "What is 37 * 43? Show the multiplication steps.",
    "Give three tips for writing readable code.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "What does the Linux command `chmod 755 file` do?",
    "Name the planets of the solar system in order from the Sun.",
    "Write a haiku about a GPU running at night.",
]
LIST_WORDS = ("kernel memory buffer thread warp block grid tensor shape stride cache page token layer expert router "
              "gate latency bandwidth queue request batch schedule prefill decode stream event graph launch").split()


def long_prompt(seed: int) -> str:
    """About 8k tokens of a numbered pseudo log, then a question about it."""
    rng = random.Random(seed)
    list_lines = []
    for index in range(360):
        words = " ".join(rng.choice(LIST_WORDS) for _ in range(8))
        list_lines.append(f"[{index:04d}] step={rng.randrange(100000)} value={rng.randrange(1000)} note: {words}")
    target = rng.randrange(360)
    return "Here is a log:\n" + "\n".join(list_lines) + f"\n\nWhat is the value and the note on line [{target:04d}]? Then count how many lines mention 'expert'."


def main() -> None:
    list_prompts = LIST_SHORT + [long_prompt(1000 + seed) for seed in range(10)]
    for index, content in enumerate(list_prompts):
        print(json.dumps({"id": index, "messages": [{"role": "user", "content": content}]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
