from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from pathlib import Path
import os

temp_dir = Path(os.environ.get('TMPDIR'))

max_seq_length = 4096 
dtype = None # None for auto detection
load_in_4bit = True 
model_name = "unsloth/llama-3.1-8b-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 64,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 256,
    lora_dropout = 0, # Optimized to 0 for Unsloth
    bias = "none",    # Optimized to "none" for Unsloth
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

dataset = load_dataset("billsum", split="ca_test")

# Unsloth prefers a prompt-response format in a single 'text' column
prompt_format = """### Instruction:
You are a legal expert. Provide a concise, three-sentence summary of the following legislative bill focusing on the primary legal obligations created.:
{}

### Summary:
{}"""

def formatting_prompts_func(examples):
    texts = []
    for text, summary in zip(examples["text"], examples["summary"]):
        t = prompt_format.format(text, summary) + tokenizer.eos_token
        texts.append(t)
    return { "text" : texts, }

dataset = dataset.map(formatting_prompts_func, batched = True)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    args = TrainingArguments(
        per_device_train_batch_size = 8,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 200,
        learning_rate = 2e-1,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = temp_dir/"unsloth_outputs",
    ),
)

trainer.train()
model.save_pretrained(temp_dir/"llama-billsum-unsloth-adapter")
tokenizer.save_pretrained(temp_dir/"llama-billsum-unsloth-adapter")