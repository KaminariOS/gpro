from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
ANSWER_TAG_RE = re.compile(r"(?:final answer|answer)\s*[:=]\s*(.+)", re.IGNORECASE | re.DOTALL)
MATH_TOKEN_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate math correctness on held-out prompts.")
    parser.add_argument("--eval-records", type=Path, required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--trace-adapter", type=Path, required=True)
    parser.add_argument("--final-adapter", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def format_prompt(prompt: str) -> str:
    return f"<|USER|>\n{prompt.strip()}\n\n<|ASSISTANT|>\n"


def load_model(model_name: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    return model


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    texts = [format_prompt(prompt) for prompt in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
    generations: list[str] = []
    for row, input_len in zip(output, input_lengths, strict=True):
        generated = row[int(input_len):]
        generations.append(tokenizer.decode(generated, skip_special_tokens=True).strip())
    return generations


def extract_candidate_answer(text: str) -> str:
    boxed = BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()

    answer_tag = ANSWER_TAG_RE.search(text)
    if answer_tag:
        return answer_tag.group(1).strip().splitlines()[0].strip()

    matches = MATH_TOKEN_RE.findall(text)
    if matches:
        return matches[-1].strip()

    return text.strip().splitlines()[-1].strip()


def normalize_answer(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace("\\(", "").replace("\\)", "")
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.rstrip(".")
    cleaned = cleaned.strip()

    if "=" in cleaned:
        cleaned = cleaned.split("=")[-1].strip()

    boxed = BOXED_RE.findall(cleaned)
    if boxed:
        cleaned = boxed[-1].strip()

    match = MATH_TOKEN_RE.fullmatch(cleaned)
    if match:
        return match.group(0)

    matches = MATH_TOKEN_RE.findall(cleaned)
    if matches:
        return matches[-1]

    return " ".join(cleaned.split()).lower()


def score_predictions(records: list[dict[str, str]], generations: list[str]) -> tuple[int, list[dict[str, object]]]:
    results: list[dict[str, object]] = []
    correct = 0
    for record, generation in zip(records, generations, strict=True):
        predicted = extract_candidate_answer(generation)
        predicted_norm = normalize_answer(predicted)
        gold_norm = normalize_answer(record["gold_answer"])
        is_correct = predicted_norm == gold_norm
        correct += int(is_correct)
        results.append(
            {
                "prompt": record["prompt"],
                "gold_answer": record["gold_answer"],
                "gold_normalized": gold_norm,
                "generated_text": generation,
                "predicted_answer": predicted,
                "predicted_normalized": predicted_norm,
                "correct": is_correct,
            }
        )
    return correct, results


def main() -> None:
    args = parse_args()
    records = [json.loads(line) for line in args.eval_records.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    trace_model = PeftModel.from_pretrained(load_model(args.model_name), args.trace_adapter)
    final_model = PeftModel.from_pretrained(load_model(args.model_name), args.final_adapter)

    prompts = [record["prompt"] for record in records]

    trace_generations: list[str] = []
    final_generations: list[str] = []
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        trace_generations.extend(generate_batch(trace_model, tokenizer, batch_prompts, args.max_new_tokens))
        final_generations.extend(generate_batch(final_model, tokenizer, batch_prompts, args.max_new_tokens))

    trace_correct, trace_results = score_predictions(records, trace_generations)
    final_correct, final_results = score_predictions(records, final_generations)

    summary = {
        "num_examples": len(records),
        "trace_correct": trace_correct,
        "trace_accuracy": trace_correct / max(len(records), 1),
        "final_correct": final_correct,
        "final_accuracy": final_correct / max(len(records), 1),
    }
    print(json.dumps(summary, indent=2))

    if args.output_json:
        payload = {
            "summary": summary,
            "trace_results": trace_results,
            "final_results": final_results,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
