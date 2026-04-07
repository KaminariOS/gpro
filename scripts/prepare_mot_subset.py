from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset


THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare tiny trace/final-only Open-R1 subsets.")
    parser.add_argument("--dataset", default="open-r1/Mixture-of-Thoughts")
    parser.add_argument("--config", default="all", choices=["all", "code", "math", "science"])
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mot_demo"))
    parser.add_argument("--max-examples", type=int, default=384)
    parser.add_argument("--max-train-examples", type=int, default=320)
    parser.add_argument("--max-eval-examples", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def extract_turns(messages: list[dict[str, str]]) -> tuple[str, str]:
    if len(messages) < 2:
        raise ValueError("expected at least one user turn and one assistant turn")

    user_text = messages[0]["content"].strip()
    assistant_text = messages[1]["content"].strip()
    return user_text, assistant_text


def extract_final_answer(assistant_text: str) -> str:
    stripped = THINK_BLOCK_RE.sub("", assistant_text).strip()
    if stripped:
        return stripped

    match = THINK_BLOCK_RE.search(assistant_text)
    if match:
        # Fall back to the reasoning content if the source example contains
        # only a think block. This keeps the demo robust across source domains.
        return match.group(1).strip()

    return assistant_text.strip()


def make_record(user_text: str, assistant_text: str) -> dict[str, object]:
    return {
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset, args.config, split=args.split, streaming=args.streaming)
    if args.streaming:
        dataset = dataset.shuffle(seed=args.seed, buffer_size=max(args.max_examples * 4, 1000))
    else:
        dataset = dataset.shuffle(seed=args.seed)

    trace_rows: list[dict[str, object]] = []
    final_rows: list[dict[str, object]] = []
    prompt_rows: list[str] = []
    eval_records: list[dict[str, str]] = []

    for example in dataset:
        if example.get("num_tokens", 0) > args.max_tokens:
            continue

        try:
            user_text, assistant_text = extract_turns(example["messages"])
        except Exception:
            continue

        final_answer = extract_final_answer(assistant_text)
        if not user_text or not assistant_text or not final_answer:
            continue

        trace_rows.append(make_record(user_text, assistant_text))
        final_rows.append(make_record(user_text, final_answer))
        prompt_rows.append(user_text)
        eval_records.append(
            {
                "prompt": user_text,
                "gold_answer": final_answer,
                "source": str(example.get("source", "")),
            }
        )

        if len(trace_rows) >= args.max_examples:
            break

    if len(trace_rows) < args.max_train_examples + args.max_eval_examples:
        raise ValueError(
            "not enough filtered examples for the requested split sizes: "
            f"got {len(trace_rows)}"
        )

    train_end = args.max_train_examples
    eval_end = args.max_train_examples + args.max_eval_examples

    write_jsonl(args.output_dir / "trace_train.jsonl", trace_rows[:train_end])
    write_jsonl(args.output_dir / "trace_eval.jsonl", trace_rows[train_end:eval_end])
    write_jsonl(args.output_dir / "final_train.jsonl", final_rows[:train_end])
    write_jsonl(args.output_dir / "final_eval.jsonl", final_rows[train_end:eval_end])
    write_jsonl(args.output_dir / "eval_records.jsonl", eval_records[train_end:eval_end])

    with (args.output_dir / "eval_prompts.txt").open("w", encoding="utf-8") as handle:
        for prompt in prompt_rows[train_end:eval_end]:
            handle.write(prompt.replace("\n", "\\n") + "\n")

    summary = {
        "dataset": args.dataset,
        "config": args.config,
        "max_tokens": args.max_tokens,
        "train_examples": args.max_train_examples,
        "eval_examples": args.max_eval_examples,
        "written_dir": str(args.output_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
