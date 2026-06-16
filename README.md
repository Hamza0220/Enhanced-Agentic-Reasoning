# Enhanced Agentic Reasoning via Multi-Tool GRPO with Curriculum Reward Shaping

Fine-tuning **Qwen2.5-7B-Instruct** on GSM8K using GRPO (Group Relative Policy Optimization) with LoRA adapters and multi-tool reward shaping.

## Project Structure

```
qwen-grpo-gsm8k/
├── src/
│   ├── tools.py          # Python executor, unit converter, step verifier
│   ├── rewards.py        # Correctness, format, and tool-use reward functions
│   ├── dataset.py        # GSM8K dataset loading and prompt formatting
│   ├── train.py          # GRPO training pipeline
│   └── evaluate.py       # Evaluation on test set
├── configs/
│   └── grpo_config.py    # Centralized hyperparameter config
├── results/              # Evaluation outputs (auto-generated)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Model & Dataset
- **Base Model**: `Qwen2.5-7B-Instruct` (4-bit quantized via Unsloth)
- **Dataset**: `openai/gsm8k`
- **Training**: GRPO with 3 reward functions, LoRA (r=16)
- **Hardware**: Kaggle T4 GPU

## Training

```bash
python src/train.py
```

## Evaluation

```bash
python src/evaluate.py
```

## Tools Available to Model

| Tag | Purpose |
|-----|---------|
| `<python>code</python>` | Run Python/SymPy for arithmetic |
| `<unit_convert>query</unit_convert>` | Convert units (e.g. miles to km) |
| `<verify>expr = expected</verify>` | Verify intermediate steps |

## Reward Design

| Reward | Weight | Condition |
|--------|--------|-----------|
| Correctness | 1.0 / 0.5 / -1.0 | Exact / within 5% / wrong |
| Format | 0.2 | Has `<think>` and `<answer>` tags |
| Tool Use | 0.1 | Used at least one tool correctly |

## Results

Evaluation on **GSM8K test set** after two-phase GRPO training (Phase 1: 200 steps correctness-only, Phase 2: 200 steps full reward).

| Metric | Score |
|--------|-------|
| **Accuracy** | **85.0%** (85/100 samples) |
| Format Compliance | 68.0% (68/100) |
| Tool Usage | 16.0% (16/100) |

**Training Setup**
- Phase 1 (steps 1–200): correctness reward only (R1-style)
- Phase 2 (steps 201–400): correctness + format + tool-use rewards
- Hardware: Kaggle T4 GPU (14.5 GB VRAM)
- Model loaded in 4-bit quantization via Unsloth

**Notes**
- Tool usage (16%) was lower than expected; the model preferred direct reasoning over `<python>` calls for simpler problems.
- Format compliance (68%) reflects partial adoption of the `<think>/<answer>` template — Phase 2 training improved this over Phase 1's 0%.
- Full results JSON saved to `results/eval_results.json`.
