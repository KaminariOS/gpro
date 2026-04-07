# Tiny Open-R1 Distillation Demo

This repo contains a small QLoRA demo sized for a class presentation, not a full Open-R1 reproduction.

It does three things:

1. downloads a small subset of `open-r1/Mixture-of-Thoughts`
2. creates matched `trace` and `final-only` datasets from the same examples
3. fine-tunes `Qwen/Qwen3.5-0.8B-Base` with QLoRA and compares generations before and after training

## Run modes

There are two supported ways to run the experiment:

- self-contained notebook:
  - open [output/jupyter-notebook/math-distillation-trace-vs-final-only.ipynb](output/jupyter-notebook/math-distillation-trace-vs-final-only.ipynb)
  - this notebook does not import from `scripts/`
  - it is meant for Colab or a local Jupyter kernel and contains the full training and eval logic inline
- standalone scripts:
  - use the commands below when you want to run the experiment from the shell
  - this is the better option for longer runs, repeatable CLI workflows, or debugging one stage at a time

If you are using the notebook, you do not need to run the scripts manually unless you specifically want the CLI workflow.

## Quick start

Prepare a tiny dataset:

```bash
uv run python scripts/prepare_mot_subset.py \
  --output-dir data/mot_demo \
  --config all \
  --max-examples 384 \
  --max-train-examples 320 \
  --max-eval-examples 64 \
  --max-tokens 4096
```

Train the trace model:

```bash
uv run python scripts/run_sft.py \
  --dataset-path data/mot_demo/trace_train.jsonl \
  --eval-dataset-path data/mot_demo/trace_eval.jsonl \
  --model-name Qwen/Qwen3.5-0.8B-Base \
  --output-dir runs/qwen35-08b-base-trace \
  --run-name qwen35-08b-base-trace \
  --max-seq-length 2048 \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --save-steps 50 \
  --eval-steps 25 \
  --logging-steps 5 \
  --max-steps 60
```

Train the answer-only model:

```bash
uv run python scripts/run_sft.py \
  --dataset-path data/mot_demo/final_train.jsonl \
  --eval-dataset-path data/mot_demo/final_eval.jsonl \
  --model-name Qwen/Qwen3.5-0.8B-Base \
  --output-dir runs/qwen35-08b-base-final \
  --run-name qwen35-08b-base-final \
  --max-seq-length 1536 \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --save-steps 50 \
  --eval-steps 25 \
  --logging-steps 5 \
  --max-steps 60
```

Compare base vs adapters on the same prompts:

```bash
uv run python scripts/compare_generations.py \
  --prompt-file data/mot_demo/eval_prompts.txt \
  --model-name Qwen/Qwen3.5-0.8B-Base \
  --trace-adapter runs/qwen35-08b-base-trace \
  --final-adapter runs/qwen35-08b-base-final \
  --max-new-tokens 256
```

Math-only correctness eval:

```bash
uv run python scripts/prepare_mot_subset.py \
  --output-dir data/mot_math \
  --config math \
  --max-examples 384 \
  --max-train-examples 320 \
  --max-eval-examples 64 \
  --max-tokens 4096

uv run python scripts/eval_math_accuracy.py \
  --eval-records data/mot_math/eval_records.jsonl \
  --model-name Qwen/Qwen3.5-0.8B-Base \
  --trace-adapter runs/qwen35-08b-base-trace-15-assistant-only \
  --final-adapter runs/qwen35-08b-base-final-15-assistant-only \
  --max-new-tokens 256 \
  --output-json output/math_eval.json
```

## Script reference

`scripts/prepare_mot_subset.py`
- downloads and filters a subset from `open-r1/Mixture-of-Thoughts`
- writes matched `trace_*`, `final_*`, and `eval_records.jsonl` files

`scripts/run_sft.py`
- runs QLoRA supervised fine-tuning on one JSONL dataset
- loss is computed only on assistant tokens

`scripts/eval_math_accuracy.py`
- runs held-out math evaluation
- extracts one candidate final answer from each generation
- scores exact match after simple normalization

`scripts/compare_generations.py`
- prints side-by-side generations for base, trace adapter, and final-only adapter
- useful for qualitative inspection, not formal scoring

## Notes

- This is intentionally small enough to demo on one 32 GB GPU.
- For a live presentation, pre-download the base model and dataset beforehand.
- If `bitsandbytes` gives you trouble on the target machine, switch to LoRA without 4-bit quantization by adding `--no-4bit` to `run_sft.py`.
