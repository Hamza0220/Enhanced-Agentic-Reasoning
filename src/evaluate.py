import os, sys, json, re, torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unsloth import FastLanguageModel
from datasets import load_dataset
from configs.grpo_config import SAVE_DIR, MAX_SEQ_LEN, LOAD_IN_4BIT, RESULTS_DIR
from src.rewards import extract_answer

P2_PROMPT = """You are a math reasoning assistant. 
Solve problems step by step using this format:

<think>
Step-by-step reasoning here...
Optionally use: <python>code</python> for calculations
</think>
<answer>final numeric answer</answer>"""


def load_model(model_path=SAVE_DIR):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = model_path,
        max_seq_length = MAX_SEQ_LEN,
        load_in_4bit   = LOAD_IN_4BIT,
        dtype          = None,
    )
    FastLanguageModel.for_inference(model)
    print(f"✅ Model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    return model, tokenizer


def evaluate_sample(model, tokenizer, example):
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": P2_PROMPT},
         {"role": "user",   "content": example["question"]}],
        tokenize=True, add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        out = model.generate(
            inputs, max_new_tokens=512,
            temperature=0.1, do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    text     = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
    true_ans = example["answer"].split("####")[-1].strip()
    pred     = extract_answer(text)

    try:
        correct = abs(float(pred) - float(true_ans)) < 1e-2
    except:
        correct = False

    has_format = all(t in text for t in ["<think>", "</think>", "<answer>", "</answer>"])
    has_tool   = "<python>" in text and "</python>" in text

    return correct, has_format, has_tool, text


def run_evaluation(model, tokenizer, n_samples=100):
    dataset   = load_dataset("openai/gsm8k", "main")
    test_data = dataset["test"].select(range(n_samples))

    correct = fmt = tool = 0

    for i, ex in enumerate(test_data):
        c, f, t, _ = evaluate_sample(model, tokenizer, ex)
        if c: correct += 1
        if f: fmt     += 1
        if t: tool    += 1
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_samples}] Acc: {correct/(i+1)*100:.1f}%")

    results = {
        "model"              : SAVE_DIR,
        "dataset"            : f"GSM8K test ({n_samples} samples)",
        "accuracy"           : correct,
        "format_compliance"  : fmt,
        "tool_usage"         : tool,
        "accuracy_pct"       : round(correct / n_samples * 100, 2),
        "format_pct"         : round(fmt     / n_samples * 100, 2),
        "tool_pct"           : round(tool    / n_samples * 100, 2),
    }

    print(f"""
{'='*40}
  Accuracy  : {correct}/{n_samples} ({results['accuracy_pct']}%)
  Format    : {fmt}/{n_samples}  ({results['format_pct']}%)
  Tool Use  : {tool}/{n_samples} ({results['tool_pct']}%)
{'='*40}""")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {out_path}")
    return results


if __name__ == "__main__":
    model, tokenizer = load_model()
    run_evaluation(model, tokenizer, n_samples=100)
