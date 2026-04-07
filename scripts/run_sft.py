from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"


def format_example(messages: list[dict[str, str]], include_assistant: bool) -> str:
    parts: list[str] = []
    for message in messages:
        role = message["role"].strip().upper()
        content = message["content"].strip()
        if role == "ASSISTANT" and not include_assistant:
            continue
        parts.append(f"<|{role}|>\n{content}")
    return "\n\n".join(parts).strip()


class LossPrinterCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[override]
        if not logs:
            return
        pieces = []
        if "loss" in logs:
            pieces.append(f"loss={logs['loss']:.4f}")
        if "eval_loss" in logs:
            pieces.append(f"eval_loss={logs['eval_loss']:.4f}")
        if "learning_rate" in logs:
            pieces.append(f"lr={logs['learning_rate']:.2e}")
        if pieces:
            print(f"[step {state.global_step}] " + " ".join(pieces), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny QLoRA SFT on chat-formatted JSONL.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--eval-dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", default="qwen35-08b-sft")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def make_quant_config(enabled: bool) -> BitsAndBytesConfig | None:
    if not enabled:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def render_messages(example: dict[str, object], tokenizer: AutoTokenizer) -> dict[str, str]:
    del tokenizer
    prompt_text = format_example(example["messages"], include_assistant=False) + "\n\n<|ASSISTANT|>\n"
    full_text = prompt_text + example["messages"][-1]["content"].strip()
    return {"text": full_text, "prompt_text": prompt_text}


def tokenize_batch(
    batch: dict[str, list[str]],
    tokenizer: AutoTokenizer,
    max_seq_length: int,
) -> dict[str, list[list[int]]]:
    input_ids: list[list[int]] = []
    attention_masks: list[list[int]] = []
    labels: list[list[int]] = []

    for full_text, prompt_text in zip(batch["text"], batch["prompt_text"], strict=True):
        full_tokens = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            add_special_tokens=True,
        )
        prompt_tokens = tokenizer(
            prompt_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            add_special_tokens=True,
        )

        ids = full_tokens["input_ids"]
        mask = full_tokens["attention_mask"]
        prompt_len = min(len(prompt_tokens["input_ids"]), len(ids))
        row_labels = [-100] * prompt_len + ids[prompt_len:]

        input_ids.append(ids)
        attention_masks.append(mask)
        labels.append(row_labels)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_to = [] if args.report_to == "none" else [args.report_to]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = make_quant_config(not args.no_4bit)
    model_kwargs = {
        "attn_implementation": "sdpa",
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    train_dataset = load_dataset("json", data_files=str(args.dataset_path), split="train")
    eval_dataset = load_dataset("json", data_files=str(args.eval_dataset_path), split="train")
    train_dataset = train_dataset.map(lambda row: render_messages(row, tokenizer), remove_columns=train_dataset.column_names)
    eval_dataset = eval_dataset.map(lambda row: render_messages(row, tokenizer), remove_columns=eval_dataset.column_names)
    train_dataset = train_dataset.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, peft_config)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available(),
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        report_to=report_to,
        seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[LossPrinterCallback()],
    )
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
