from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"


def format_prompt(prompt: str) -> str:
    return f"<|USER|>\n{prompt.strip()}\n\n<|ASSISTANT|>\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare base and adapter generations.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--trace-adapter", type=Path, required=True)
    parser.add_argument("--final-adapter", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--num-prompts", type=int, default=3)
    return parser.parse_args()


def load_model(model_name: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    return model


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    text = format_prompt(prompt)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()
    prompts = [line.replace("\\n", "\n").strip() for line in args.prompt_file.read_text(encoding="utf-8").splitlines()]
    prompts = [prompt for prompt in prompts if prompt][: args.num_prompts]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_model(args.model_name)
    trace_model = PeftModel.from_pretrained(load_model(args.model_name), args.trace_adapter)
    final_model = PeftModel.from_pretrained(load_model(args.model_name), args.final_adapter)

    for idx, prompt in enumerate(prompts, start=1):
        print("=" * 100)
        print(f"PROMPT {idx}")
        print(prompt)
        print("\n[base]")
        print(generate_text(base_model, tokenizer, prompt, args.max_new_tokens))
        print("\n[trace adapter]")
        print(generate_text(trace_model, tokenizer, prompt, args.max_new_tokens))
        print("\n[final-only adapter]")
        print(generate_text(final_model, tokenizer, prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
