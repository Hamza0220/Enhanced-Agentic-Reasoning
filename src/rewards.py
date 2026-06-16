import re


def extract_answer(text: str) -> str:
    """Extract final numeric answer from model output."""
    # Method 1: proper <answer> tags
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return re.sub(r"[^\d.\-]", "", match.group(1).strip())
    # Method 2: last number fallback
    numbers = re.findall(r"-?\d+\.?\d*", text)
    return numbers[-1] if numbers else ""


def reward_correctness(completions, answer, **kwargs) -> list[float]:
    """Reward 1: +1.0 exact, +0.5 within 5%, -1.0 wrong."""
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        predicted = extract_answer(text)
        try:
            diff = abs(float(predicted) - float(answer))
            if diff < 1e-2:
                rewards.append(1.0)
            elif diff / (abs(float(answer)) + 1e-8) < 0.05:
                rewards.append(0.5)
            else:
                rewards.append(-1.0)
        except:
            rewards.append(-1.0)
    return rewards


def reward_format(completions, **kwargs) -> list[float]:
    """Reward 2: +0.2 if <think> and <answer> tags present."""
    required = ["<think>", "</think>", "<answer>", "</answer>"]
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        rewards.append(0.2 if all(tag in text for tag in required) else 0.0)
    return rewards


def reward_tool(completions, **kwargs) -> list[float]:
    """Reward 3: +0.1 if at least one tool used correctly."""
    tool_tags  = ["<python>",  "<unit_convert>",  "<verify>"]
    close_tags = ["</python>", "</unit_convert>", "</verify>"]
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        used  = any(tag in text for tag in tool_tags)
        valid = any(tag in text for tag in close_tags)
        rewards.append(0.1 if (used and valid) else 0.0)
    return rewards
