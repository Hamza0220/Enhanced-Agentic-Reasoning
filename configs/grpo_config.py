import os

# Paths
MODEL_PATH  = "/kaggle/input/models/qwen-lm/qwen2.5/transformers/7b-instruct/1"
OUTPUT_DIR  = "/kaggle/working/grpo_checkpoints"
SAVE_DIR    = "/kaggle/working/final_model_v2"
RESULTS_DIR = "/kaggle/working/results"

# Model
MAX_SEQ_LEN  = 1024
LOAD_IN_4BIT = True

# LoRA
LORA_R        = 16
LORA_ALPHA    = 16
LORA_DROPOUT  = 0
LORA_TARGETS  = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

# Phase 1 — correctness only
P1_CONFIG = dict(
    output_dir                  = OUTPUT_DIR,
    max_steps                   = 200,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    learning_rate               = 5e-5,
    num_generations             = 4,
    max_prompt_length           = 512,
    max_completion_length       = 512,
    logging_steps               = 10,
    save_steps                  = 50,
    save_total_limit            = 3,
    fp16=True, bf16=False,
    report_to="none",
    seed=42,
)

# Phase 2 — correctness + format + tool
P2_CONFIG = dict(
    output_dir                  = "/kaggle/working/phase2",
    max_steps                   = 200,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    learning_rate               = 2e-5,
    num_generations             = 4,
    max_prompt_length           = 512,
    max_completion_length       = 512,
    temperature                 = 0.8,
    logging_steps               = 10,
    save_steps                  = 50,
    save_total_limit            = 3,
    fp16=True, bf16=False,
    report_to="none",
    seed=42,
)
