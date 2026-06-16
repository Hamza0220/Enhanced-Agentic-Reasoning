from datasets import load_dataset

# Phase 1 system prompt (full tool set)
SYSTEM_PROMPT = """You are a math reasoning assistant with access to three tools:

1. <python>code</python> → Runs Python (SymPy/NumPy) for arithmetic and algebra
2. <unit_convert>query</unit_convert> → Converts units (e.g. miles to km)
3. <verify>expression</verify> → Verifies if an intermediate step is correct

Always follow this format:
<think> step-by-step reasoning </think>
<python> python code if needed </python>
<output> tool result </output>
<answer> final numeric answer </answer>"""

# Phase 2 system prompt (simplified, tool-focused)
P2_PROMPT = """You are a math reasoning assistant with tools:
1. <python>code</python> → Python/SymPy for calculations
2. <verify>expr = expected</verify> → verify a step

Always use this format:
<think> reasoning </think>
<python> code if needed </python>
<answer> final number </answer>"""


def format_prompt(example):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": example["question"]},
        ],
        "answer": example["answer"].split("####")[-1].strip(),
    }


def format_p2(example):
    return {
        "prompt": [
            {"role": "system", "content": P2_PROMPT},
            {"role": "user",   "content": example["question"]},
        ],
        "answer": example["answer"].split("####")[-1].strip(),
    }


def get_datasets():
    """Phase 1 datasets."""
    dataset = load_dataset("openai/gsm8k", "main")
    train   = dataset["train"].map(format_prompt)
    test    = dataset["test"].map(format_prompt)
    print(f"Train: {len(train)} | Test: {len(test)}")
    return train, test


def get_phase2_datasets():
    """Phase 2 datasets with tool-focused prompt."""
    dataset = load_dataset("openai/gsm8k", "main")
    train   = dataset["train"].map(format_p2)
    test    = dataset["test"].map(format_p2)
    print(f"[Phase2] Train: {len(train)} | Test: {len(test)}")
    return train, test


if __name__ == "__main__":
    train, test = get_datasets()
    sample = train[0]
    for msg in sample["prompt"]:
        print(f"[{msg['role'].upper()}]: {msg['content'][:100]}...")
    print(f"\nAnswer: {sample['answer']}")
