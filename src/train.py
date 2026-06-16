import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

from configs.grpo_config import (
    MODEL_PATH, SAVE_DIR,
    MAX_SEQ_LEN, LOAD_IN_4BIT,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS,
    P1_CONFIG, P2_CONFIG,
)
from src.dataset import get_datasets, get_phase2_datasets
from src.rewards import reward_correctness, reward_format, reward_tool


def load_base_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name   = MODEL_PATH,
        max_seq_length = MAX_SEQ_LEN,
        load_in_4bit   = LOAD_IN_4BIT,
        dtype          = None,
        device_map     = {"": torch.cuda.current_device()},
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r                          = LORA_R,
        lora_alpha                 = LORA_ALPHA,
        lora_dropout               = LORA_DROPOUT,
        bias                       = "none",
        use_gradient_checkpointing = "unsloth",
        random_state               = 42,
        target_modules             = LORA_TARGETS,
    )
    print("Model + LoRA ready ✅")
    model.print_trainable_parameters()
    return model, tokenizer


def phase1(model, tokenizer, train_data):
    """Phase 1: correctness reward only (R1 style)."""
    print("\n=== Phase 1: Correctness Only ===")
    config = GRPOConfig(**P1_CONFIG)
    trainer = GRPOTrainer(
        model            = model,
        args             = config,
        reward_funcs     = [reward_correctness],
        train_dataset    = train_data,
        processing_class = tokenizer,
    )
    trainer.train()
    print("Phase 1 done ✅")
    return model


def phase2(model, tokenizer, train_data):
    """Phase 2: correctness + format + tool rewards."""
    print("\n=== Phase 2: Full Reward Suite ===")
    config = GRPOConfig(**P2_CONFIG)
    trainer = GRPOTrainer(
        model            = model,
        args             = config,
        reward_funcs     = [reward_correctness, reward_format, reward_tool],
        train_dataset    = train_data,
        processing_class = tokenizer,
    )
    trainer.train()
    print("Phase 2 done ✅")
    return model


def save_model(model, tokenizer):
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Model saved → {SAVE_DIR} ✅")


if __name__ == "__main__":
    train_p1, _ = get_datasets()         # phase 1 dataset (full system prompt)
    train_p2, _ = get_phase2_datasets()  # phase 2 dataset (tool-focused prompt)

    model, tokenizer = load_base_model()
    model = phase1(model, tokenizer, train_p1)
    model = phase2(model, tokenizer, train_p2)
    save_model(model, tokenizer)
