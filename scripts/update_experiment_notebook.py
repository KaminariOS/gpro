from __future__ import annotations

import json
import re
from pathlib import Path


NOTEBOOK_PATH = Path("output/jupyter-notebook/math-distillation-trace-vs-final-only.ipynb")


def normalize_block(text: str) -> str:
    raw = text.strip("\n")
    lines = raw.split("\n")
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return ""
    margin = len(re.match(r"^[ \t]*", non_empty[0]).group(0))
    prefix = " " * margin
    normalized_lines = []
    for line in lines:
        if line.startswith(prefix):
            normalized_lines.append(line[margin:])
        else:
            normalized_lines.append(line)
    return "\n".join(normalized_lines)


def md_cell(text: str) -> dict[str, object]:
    normalized = normalize_block(text)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in normalized.split("\n")],
    }


def code_cell(text: str) -> dict[str, object]:
    normalized = normalize_block(text)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in normalized.split("\n")],
    }


def main() -> None:
    notebook = {
        "cells": [
            md_cell(
                """
                # Experiment: Math Distillation Trace vs Final-Only

                ## Objective

                Compare two supervised distillation targets on a small student model:

                - `trace + final answer`
                - `final answer only`

                The notebook is runnable. It can:

                - prepare the math subset locally
                - launch local training runs
                - launch local evaluation runs
                - load produced JSON artifacts
                - plot the results
                """
            ),
            code_cell(
                """
                from __future__ import annotations

                import json
                import os
                import re
                from pathlib import Path

                import matplotlib.pyplot as plt
                import torch
                from datasets import load_dataset
                from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
                from transformers import (
                    AutoModelForCausalLM,
                    AutoTokenizer,
                    BitsAndBytesConfig,
                    DataCollatorForLanguageModeling,
                    Trainer,
                    TrainerCallback,
                    TrainingArguments,
                )

                MODEL = "Qwen/Qwen3.5-0.8B-Base"
                DATASET_DIR = "data/mot_math_300"
                TRAIN_EXAMPLES = 240
                EVAL_EXAMPLES = 60
                BATCH_SIZE = 8
                MAX_NEW_TOKENS = 128

                LOCAL_RESULTS_DIR = Path("output/jupyter-notebook")
                LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

                THINK_BLOCK_RE = re.compile(r"<think>\\s*(.*?)\\s*</think>\\s*", re.DOTALL)
                BOXED_RE = re.compile(r"\\\\boxed\\{([^{}]+)\\}")
                ANSWER_TAG_RE = re.compile(r"(?:final answer|answer)\\s*[:=]\\s*(.+)", re.IGNORECASE | re.DOTALL)
                MATH_TOKEN_RE = re.compile(r"-?\\d+(?:,\\d{3})*(?:\\.\\d+)?(?:/\\d+)?")


                class LossPrinterCallback(TrainerCallback):
                    def on_log(self, args, state, control, logs=None, **kwargs):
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


                def extract_turns(messages: list[dict[str, str]]) -> tuple[str, str]:
                    if len(messages) < 2:
                        raise ValueError("expected at least one user turn and one assistant turn")
                    return messages[0]["content"].strip(), messages[1]["content"].strip()


                def extract_final_answer(assistant_text: str) -> str:
                    stripped = THINK_BLOCK_RE.sub("", assistant_text).strip()
                    if stripped:
                        return stripped
                    match = THINK_BLOCK_RE.search(assistant_text)
                    if match:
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
                            handle.write(json.dumps(row, ensure_ascii=False) + "\\n")


                def format_example(messages: list[dict[str, str]], include_assistant: bool) -> str:
                    parts = []
                    for message in messages:
                        role = message["role"].strip().upper()
                        content = message["content"].strip()
                        if role == "ASSISTANT" and not include_assistant:
                            continue
                        parts.append(f"<|{role}|>\\n{content}")
                    return "\\n\\n".join(parts).strip()


                def render_messages(example: dict[str, object], tokenizer: AutoTokenizer) -> dict[str, str]:
                    del tokenizer
                    prompt_text = format_example(example["messages"], include_assistant=False) + "\\n\\n<|ASSISTANT|>\\n"
                    full_text = prompt_text + example["messages"][-1]["content"].strip()
                    return {"text": full_text, "prompt_text": prompt_text}


                def tokenize_batch(
                    batch: dict[str, list[str]],
                    tokenizer: AutoTokenizer,
                    max_seq_length: int,
                ) -> dict[str, list[list[int]]]:
                    input_ids = []
                    attention_masks = []
                    labels = []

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


                def format_prompt(prompt: str) -> str:
                    return f"<|USER|>\\n{prompt.strip()}\\n\\n<|ASSISTANT|>\\n"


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
                    generations = []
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
                    cleaned = cleaned.replace("\\\\(", "").replace("\\\\)", "")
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
                    results = []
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
                """
            ),
            md_cell(
                """
                ## Setup Summary

                - Base model: `Qwen/Qwen3.5-0.8B-Base`
                - Dataset: `open-r1/Mixture-of-Thoughts`, `math` config
                - Local subset used for experiments: `240` train / `60` eval
                - Loss: assistant-only token cross-entropy
                - Evaluation: exact held-out answer correctness after normalization
                - Decoding for eval: deterministic generation with `max_new_tokens=128`

                The cells below run directly as Python in the notebook kernel.
                """
            ),
            code_cell(
                """
                os.environ.setdefault("WANDB_PROJECT", "gpro-openr1-math")
                os.environ.setdefault("WANDB_MODE", "online")
                """
            ),
            code_cell(
                """
                def prepare_math_subset(
                    output_dir: str = DATASET_DIR,
                    dataset_name: str = "open-r1/Mixture-of-Thoughts",
                    config: str = "math",
                    split: str = "train",
                    max_examples: int = 300,
                    max_train_examples: int = TRAIN_EXAMPLES,
                    max_eval_examples: int = EVAL_EXAMPLES,
                    max_tokens: int = 4096,
                    seed: int = 42,
                    streaming: bool = False,
                ) -> dict:
                    output_path = Path(output_dir)
                    output_path.mkdir(parents=True, exist_ok=True)

                    dataset = load_dataset(dataset_name, config, split=split, streaming=streaming)
                    if streaming:
                        dataset = dataset.shuffle(seed=seed, buffer_size=max(max_examples * 4, 1000))
                    else:
                        dataset = dataset.shuffle(seed=seed)

                    trace_rows = []
                    final_rows = []
                    prompt_rows = []
                    eval_records = []

                    for example in dataset:
                        if example.get("num_tokens", 0) > max_tokens:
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

                        if len(trace_rows) >= max_examples:
                            break

                    required = max_train_examples + max_eval_examples
                    if len(trace_rows) < required:
                        raise ValueError(f"not enough filtered examples: got {len(trace_rows)}, need {required}")

                    train_end = max_train_examples
                    eval_end = max_train_examples + max_eval_examples

                    write_jsonl(output_path / "trace_train.jsonl", trace_rows[:train_end])
                    write_jsonl(output_path / "trace_eval.jsonl", trace_rows[train_end:eval_end])
                    write_jsonl(output_path / "final_train.jsonl", final_rows[:train_end])
                    write_jsonl(output_path / "final_eval.jsonl", final_rows[train_end:eval_end])
                    write_jsonl(output_path / "eval_records.jsonl", eval_records[train_end:eval_end])

                    with (output_path / "eval_prompts.txt").open("w", encoding="utf-8") as handle:
                        for prompt in prompt_rows[train_end:eval_end]:
                            handle.write(prompt.replace("\\n", "\\\\n") + "\\n")

                    summary = {
                        "dataset": dataset_name,
                        "config": config,
                        "train_examples": max_train_examples,
                        "eval_examples": max_eval_examples,
                        "written_dir": str(output_path),
                    }
                    print(json.dumps(summary, indent=2))
                    return summary


                # Example:
                # prepare_math_subset()
                """
            ),
            md_cell(
                """
                ## How Training Works

                The training cell below runs QLoRA supervised fine-tuning directly in the notebook.

                Each example is converted into one chat-style text sequence:

                - user prompt as `<|USER|> ...`
                - assistant target as `<|ASSISTANT|> ...`

                The loss is computed only on assistant tokens:

                - prompt tokens are masked with `-100`
                - assistant continuation tokens remain in `labels`

                This means the model is not rewarded for copying the user prompt. It is only trained to predict the assistant completion.

                Two variants are trained with the same base model and optimizer settings:

                - `trace`: assistant target contains the reasoning trace plus final answer
                - `final-only`: assistant target contains only the final answer

                Both variants use:

                - 4-bit quantized base weights
                - LoRA adapters on all linear layers
                - Hugging Face `Trainer`
                - deterministic preprocessing and the same train/eval split
                """
            ),
            code_cell(
                """
                def make_quant_config(enabled: bool = True) -> BitsAndBytesConfig | None:
                    if not enabled:
                        return None
                    return BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )


                def run_sft_experiment(
                    dataset_path: str,
                    eval_dataset_path: str,
                    output_dir: str,
                    run_name: str,
                    max_seq_length: int,
                    steps: int,
                    report_to: str = "wandb",
                    learning_rate: float = 2e-4,
                    gradient_accumulation_steps: int = 8,
                    lora_r: int = 16,
                    lora_alpha: int = 32,
                    lora_dropout: float = 0.05,
                    save_steps: int = 15,
                    eval_steps: int = 15,
                    logging_steps: int = 5,
                    per_device_train_batch_size: int = 1,
                    per_device_eval_batch_size: int = 1,
                    no_4bit: bool = False,
                    seed: int = 42,
                ) -> str:
                    output_path = Path(output_dir)
                    output_path.mkdir(parents=True, exist_ok=True)

                    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    tokenizer.padding_side = "right"

                    quantization_config = make_quant_config(not no_4bit)
                    model_kwargs = {
                        "attn_implementation": "sdpa",
                        "torch_dtype": torch.bfloat16,
                        "device_map": "auto",
                    }
                    if quantization_config is not None:
                        model_kwargs["quantization_config"] = quantization_config

                    model = AutoModelForCausalLM.from_pretrained(MODEL, **model_kwargs)
                    model.config.use_cache = False
                    if quantization_config is not None:
                        model = prepare_model_for_kbit_training(model)

                    train_dataset = load_dataset("json", data_files=str(dataset_path), split="train")
                    eval_dataset = load_dataset("json", data_files=str(eval_dataset_path), split="train")
                    train_dataset = train_dataset.map(
                        lambda row: render_messages(row, tokenizer),
                        remove_columns=train_dataset.column_names,
                    )
                    eval_dataset = eval_dataset.map(
                        lambda row: render_messages(row, tokenizer),
                        remove_columns=eval_dataset.column_names,
                    )
                    train_dataset = train_dataset.map(
                        lambda batch: tokenize_batch(batch, tokenizer, max_seq_length),
                        batched=True,
                        remove_columns=train_dataset.column_names,
                    )
                    eval_dataset = eval_dataset.map(
                        lambda batch: tokenize_batch(batch, tokenizer, max_seq_length),
                        batched=True,
                        remove_columns=eval_dataset.column_names,
                    )

                    peft_config = LoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        bias="none",
                        task_type="CAUSAL_LM",
                        target_modules="all-linear",
                    )
                    model = get_peft_model(model, peft_config)

                    training_args = TrainingArguments(
                        output_dir=str(output_path),
                        run_name=run_name,
                        learning_rate=learning_rate,
                        weight_decay=0.01,
                        warmup_ratio=0.03,
                        lr_scheduler_type="cosine",
                        num_train_epochs=1.0,
                        max_steps=steps,
                        per_device_train_batch_size=per_device_train_batch_size,
                        per_device_eval_batch_size=per_device_eval_batch_size,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        gradient_checkpointing=True,
                        bf16=torch.cuda.is_available(),
                        logging_steps=logging_steps,
                        save_steps=save_steps,
                        save_total_limit=4,
                        eval_steps=eval_steps,
                        eval_strategy="steps",
                        save_strategy="steps",
                        report_to=[] if report_to == "none" else [report_to],
                        seed=seed,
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
                    tokenizer.save_pretrained(output_path)
                    return str(output_path)


                def train_trace(steps: int) -> str:
                    return run_sft_experiment(
                        dataset_path=f"{DATASET_DIR}/trace_train.jsonl",
                        eval_dataset_path=f"{DATASET_DIR}/trace_eval.jsonl",
                        output_dir=f"runs/qwen35-08b-base-math-trace-{steps}",
                        run_name=f"qwen35-08b-base-math-trace-{steps}",
                        max_seq_length=2048,
                        steps=steps,
                    )


                def train_final(steps: int) -> str:
                    return run_sft_experiment(
                        dataset_path=f"{DATASET_DIR}/final_train.jsonl",
                        eval_dataset_path=f"{DATASET_DIR}/final_eval.jsonl",
                        output_dir=f"runs/qwen35-08b-base-math-final-{steps}",
                        run_name=f"qwen35-08b-base-math-final-{steps}",
                        max_seq_length=1536,
                        steps=steps,
                    )


                # Example:
                # train_trace(15)
                # train_final(15)
                """
            ),
            md_cell(
                """
                ## How Evaluation Works

                Evaluation uses the held-out `eval_records.jsonl` math prompts.

                For each prompt:

                - the model generates a deterministic completion with `do_sample=False`
                - the generated text is reduced to one candidate final answer
                - the gold answer is normalized the same way
                - prediction is counted correct only if the normalized strings match exactly

                The answer extractor tries, in order:

                - the last `\\boxed{...}` value
                - a line after `Final answer:` or `Answer:`
                - the last numeric-looking token
                - the last non-empty output line

                This is a simple exact-match math eval. It is useful for a small demo, but it is stricter than symbolic equivalence and may miss mathematically equivalent answers written in different forms.
                """
            ),
            code_cell(
                """
                def eval_pair(steps: int) -> dict:
                    out_name = f"output/math_eval_300_{steps}step.json"
                    records = [
                        json.loads(line)
                        for line in Path(f"{DATASET_DIR}/eval_records.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]

                    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    tokenizer.padding_side = "left"

                    trace_model = PeftModel.from_pretrained(load_model(MODEL), f"runs/qwen35-08b-base-math-trace-{steps}")
                    final_model = PeftModel.from_pretrained(load_model(MODEL), f"runs/qwen35-08b-base-math-final-{steps}")

                    prompts = [record["prompt"] for record in records]
                    trace_generations = []
                    final_generations = []
                    for start in range(0, len(prompts), BATCH_SIZE):
                        batch_prompts = prompts[start : start + BATCH_SIZE]
                        trace_generations.extend(generate_batch(trace_model, tokenizer, batch_prompts, MAX_NEW_TOKENS))
                        final_generations.extend(generate_batch(final_model, tokenizer, batch_prompts, MAX_NEW_TOKENS))

                    trace_correct, trace_results = score_predictions(records, trace_generations)
                    final_correct, final_results = score_predictions(records, final_generations)

                    summary = {
                        "num_examples": len(records),
                        "trace_correct": trace_correct,
                        "trace_accuracy": trace_correct / max(len(records), 1),
                        "final_correct": final_correct,
                        "final_accuracy": final_correct / max(len(records), 1),
                    }
                    payload = {
                        "summary": summary,
                        "trace_results": trace_results,
                        "final_results": final_results,
                    }
                    Path(out_name).parent.mkdir(parents=True, exist_ok=True)
                    Path(out_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    print(json.dumps(summary, indent=2))
                    return summary


                def eval_base() -> dict:
                    records = [
                        json.loads(line)
                        for line in Path(f"{DATASET_DIR}/eval_records.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    tokenizer.padding_side = "left"
                    model = load_model(MODEL)
                    prompts = [record["prompt"] for record in records]
                    generations = []
                    for start in range(0, len(prompts), BATCH_SIZE):
                        generations.extend(generate_batch(model, tokenizer, prompts[start : start + BATCH_SIZE], MAX_NEW_TOKENS))
                    correct, results = score_predictions(records, generations)
                    summary = {
                        "num_examples": len(records),
                        "base_correct": correct,
                        "base_accuracy": correct / max(len(records), 1),
                    }
                    Path("output/math_eval_base_300.json").write_text(
                        json.dumps({"summary": summary, "results": results}, indent=2),
                        encoding="utf-8",
                    )
                    print(json.dumps(summary, indent=2))
                    return summary


                # Example:
                # base_summary = eval_base()
                # pair_15 = eval_pair(15)
                # pair_30 = eval_pair(30)
                # pair_60 = eval_pair(60)
                """
            ),
            code_cell(
                """
                # Recorded results from the runs already executed.
                results = {
                    "base": {"steps": 0, "correct": 5, "accuracy": 5 / 60},
                    "trace_15": {"steps": 15, "correct": 7, "accuracy": 7 / 60, "eval_loss": 0.5582},
                    "final_15": {"steps": 15, "correct": 8, "accuracy": 8 / 60, "eval_loss": 0.5009},
                    "trace_30": {"steps": 30, "correct": 8, "accuracy": 8 / 60, "eval_loss": 0.5504},
                    "final_30": {"steps": 30, "correct": 11, "accuracy": 11 / 60, "eval_loss": 0.4885},
                    "trace_60": {"steps": 60, "correct": 10, "accuracy": 10 / 60},
                    "final_60": {"steps": 60, "correct": 5, "accuracy": 5 / 60},
                }

                rows = [
                    ("base", 0, results["base"]["correct"], results["base"]["accuracy"], None),
                    ("trace", 15, results["trace_15"]["correct"], results["trace_15"]["accuracy"], results["trace_15"]["eval_loss"]),
                    ("final", 15, results["final_15"]["correct"], results["final_15"]["accuracy"], results["final_15"]["eval_loss"]),
                    ("trace", 30, results["trace_30"]["correct"], results["trace_30"]["accuracy"], results["trace_30"]["eval_loss"]),
                    ("final", 30, results["final_30"]["correct"], results["final_30"]["accuracy"], results["final_30"]["eval_loss"]),
                    ("trace", 60, results["trace_60"]["correct"], results["trace_60"]["accuracy"], None),
                    ("final", 60, results["final_60"]["correct"], results["final_60"]["accuracy"], None),
                ]

                header = ("target", "steps", "correct", "accuracy", "eval_loss")
                print(f"{header[0]:<8} {header[1]:>5} {header[2]:>8} {header[3]:>10} {header[4]:>10}")
                for target, steps, correct, accuracy, eval_loss in rows:
                    loss_text = "-" if eval_loss is None else f"{eval_loss:.4f}"
                    print(f"{target:<8} {steps:>5} {correct:>8} {accuracy:>10.2%} {loss_text:>10}")
                """
            ),
            code_cell(
                """
                trace_steps = [0, 15, 30, 60]
                trace_acc = [results["base"]["accuracy"], results["trace_15"]["accuracy"], results["trace_30"]["accuracy"], results["trace_60"]["accuracy"]]
                final_steps = [0, 15, 30, 60]
                final_acc = [results["base"]["accuracy"], results["final_15"]["accuracy"], results["final_30"]["accuracy"], results["final_60"]["accuracy"]]

                plt.figure(figsize=(8, 5))
                plt.plot(trace_steps, trace_acc, marker="o", linewidth=2, label="trace + final")
                plt.plot(final_steps, final_acc, marker="o", linewidth=2, label="final only")
                plt.xticks([0, 15, 30, 60])
                plt.ylabel("Held-out math accuracy")
                plt.xlabel("Training steps")
                plt.ylim(0, 0.22)
                plt.grid(alpha=0.3)
                plt.legend()
                plt.title("Math accuracy vs training steps")
                plt.show()
                """
            ),
            md_cell(
                """
                ## Interpretation

                Observed held-out math accuracy on the same 60 problems:

                - Base model starts at `8.33%`
                - `final-only` is ahead at `15` and `30` steps
                - By `60` steps, `trace` continues improving while `final-only` collapses back to base-level accuracy

                This makes the main point of the experiment more precise:

                - short training budget favored `final-only`
                - longer training budget favored `trace`
                """
            ),
            code_cell(
                """
                wandb_links = {
                    "trace_15": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/ac5pjsj4",
                    "final_15": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/yiykyy6g",
                    "trace_30": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/eo204v3h",
                    "final_30": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/xgodwtgx",
                    "trace_60": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/wdlwgy3o",
                    "final_60": "https://wandb.ai/ko-the-university-of-north-carolina-at-chapel-hill/gpro-openr1-math/runs/2r9ft8hg",
                }

                artifacts = {
                    "eval_15": "/workspace/gpro/output/math_eval_300.json",
                    "eval_30": "/workspace/gpro/output/math_eval_300_30step.json",
                    "eval_60": "/workspace/gpro/output/math_eval_300_60step.json",
                    "base_eval": "/workspace/gpro/output/math_eval_base_300.json",
                }

                {"wandb": wandb_links, "artifacts": artifacts}
                """
            ),
            md_cell(
                """
                ## Next Steps

                - Increase the math train subset beyond `240` examples.
                - Match `trace` and `final-only` by total assistant target tokens, not only optimizer steps.
                - Inspect per-example failures from the saved JSON artifacts to understand where `trace` helps.
                - Repeat with a slightly larger student, such as a `1.5B` to `3B` model.
                """
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
