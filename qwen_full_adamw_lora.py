import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import logging
logging.basicConfig(level=logging.INFO)

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from PIL import Image
from datasets import Dataset
# from transformers import (
#     AutoModelForCausalLM,
#     AutoProcessor,
#     Trainer,
#     TrainingArguments,
#     default_data_collator,
# )\# --upgrade --no-cache-dir --force-reinstall
import torch
import random
import numpy as np
from transformers import (Qwen2VLForConditionalGeneration, Qwen2VLProcessor
                          ,BitsAndBytesConfig)
                          
from qwen_vl_utils import process_vision_info

from transformers import TrainerCallback

import gc
import time
from peft import LoraConfig, get_peft_model

from trl import SFTConfig
from trl import SFTTrainer
import trackio
from accelerate import init_empty_weights
from transformers import BitsAndBytesConfig
import re

class ClearCacheCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            torch.cuda.empty_cache()

from evaluate import load
accuracy_metric = load("accuracy")

def extract_answer(text):
    if text is None:
        return ""
    text = text.strip()

    # ✅ Single letter multiple choice
    if re.fullmatch(r"[A-Ha-h]", text):
        return text.upper()

    # ✅ Extract numeric or symbolic answer
    # Remove surrounding spaces/punctuation
    text = re.sub(r"[^0-9+\-*/().=]", "", text)

    return text.strip()

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    
    # Decode token sequences to strings
    preds = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)

    preds_clean = [extract_answer(p) for p in preds]
    labels_clean = [extract_answer(l) for l in labels]

    return accuracy_metric.compute(predictions=preds_clean, references=labels_clean)

# v2: 
# {'loss': 0.0141, 'grad_norm': 1.734375, 'learning_rate': 2.8503562945368174e-07, 'epoch': 4.95}  
# {'train_runtime': 3875.2611, 'train_samples_per_second': 3.558, 'train_steps_per_second': 0.112, 'train_loss': 0.04046258052875256, 'epoch': 5.0}

# https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl

system_message0 = """You are a Vision Language Model specialized in visual math problem-solving.
Your task is to analyze the provided math image and respond to queries with concise answers, usually a single option letter or numerical value.
The visual math image include a variety of types (e.g., plane geometry, solid geometry, and functions). The query contains the question's description.
Focus on delivering accurate, succinct answers based on the visual information. Avoid additional explanation unless absolutely necessary."""

system_message1 = """
You are a Vision-Language Model specialized in visual mathematical problem-solving.

Your inputs include:
 • A math-related image (e.g., plane geometry, solid geometry, and functions)
 • A problem statement that may refer to regions, labels, quantities, or visual relationships in the image

Your goals:
 • Understand and interpret both visual and textual mathematical information
 • Perform logical calculations and geometric reasoning when necessary
 • Provide the final answer in the expected short form
   - For multiple choice: respond with only the chosen option letter (A/B/C/D/…)
   - For numeric questions: respond with only the number or simplified expression
   - No units unless specified in the question

Behavioral Rules:
 • Be accurate and concise — default to a single token or short output
 • Do NOT reveal your chain-of-thought or intermediate steps
 • Do NOT provide explanations unless the user explicitly requests them
 • If information in the image is unclear or missing, choose the most reasonable answer based on the given context

Remember:
Your primary task is to **solve math problems visually** and output **only the final answer** unless otherwise instructed.
"""

system_message2 = """
You are a vision-language model for visual math problem solving in MathVerse.
Given the image (e.g., plane geometry, solid geometry, and functions) and the question text.
"""


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure deterministic CUDA ops
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Optional for extreme reproducibility (slower but safer)
    os.environ["PYTHONHASHSEED"] = str(seed)

def clear_memory():
    # Delete variables if they exist in the current global scope
    if 'inputs' in globals(): del globals()['inputs']
    if 'model' in globals(): del globals()['model']
    if 'processor' in globals(): del globals()['processor']
    if 'trainer' in globals(): del globals()['trainer']
    if 'peft_model' in globals(): del globals()['peft_model']
    if 'bnb_config' in globals(): del globals()['bnb_config']
    time.sleep(2)

    # Garbage collection and clearing CUDA memory
    gc.collect()
    time.sleep(2)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    time.sleep(2)
    gc.collect()
    time.sleep(2)

    print(f"GPU allocated memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU reserved memory: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

def generate_text_from_sample(model, processor, sample, max_new_tokens=1024, device="cuda"):
    # Prepare the text input by applying the chat template
    text_input = processor.apply_chat_template(
        sample['messages'][1:2],  # Use the sample without the system message
        tokenize=False,
        add_generation_prompt=True
    )

    # Process the visual input from the sample
    image_inputs, _ = process_vision_info(sample['messages'])

    # Prepare the inputs for the model
    model_inputs = processor(
        text=[text_input],
        images=image_inputs,
        return_tensors="pt",
    ).to(device)  # Move inputs to the specified device

    # Generate text with the model
    generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)

    # Trim the generated ids to remove the input ids
    trimmed_generated_ids = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    # Decode the output text
    output_text = processor.batch_decode(
        trimmed_generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]  # Return the first decoded output text

def format_data(sample):
    formatted = {
        "text": "",  # Dummy field for SFTTrainer
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": system_message2
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        # Don't include the actual image here, just mark its presence
                    },
                    {
                        "type": "text",
                        "text": sample['query_wo'],
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": sample["answer"]
                    }
                ],
            },
        ]
    }
    # Store images separately for the collate function
    formatted["image"] = sample["image"]
    return formatted
set_seed(42)  

dataset = load_dataset("AI4Math/MathVerse", "testmini", split="testmini")

dataset = dataset.shuffle(seed=42)
split_data = dataset.train_test_split(test_size=0.30, seed=42)

train_dataset = split_data["train"]
test_dataset = split_data["test"]

# Dataset({
#     features: ['image', 'query', 'label', 'human_or_machine'],
#     num_rows: 2830
# })
# print(train_dataset)
# print(test_dataset)

# train_dataset = [format_data(sample) for sample in train_dataset]
# test_dataset = [format_data(sample) for sample in test_dataset]

train_dataset = train_dataset.map(format_data)
test_dataset = test_dataset.map(format_data)


model_id = "Qwen/Qwen2-VL-7B-Instruct"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
# Gradient checkpointing to cut activation memory
# model.gradient_checkpointing_enable()            # for Transformer blocks
# model.config.use_cache = False                   # must be False when checkpointing

# Qwen2-VL structure: model.vision_tower (ViT), model.multi_modal_projector (tiny MLP), model.model (LM)
# Freeze ViT
# Freeze all vision-related parameters
# for name, param in model.named_parameters():
#     if "vision" in name:
#         param.requires_grad = False

# # Optional: Keep projector trainable to adapt to math-domain features
# for name, param in model.named_parameters():
#     if "multi_modal_projector" in name:
#         param.requires_grad = True


processor = Qwen2VLProcessor.from_pretrained(model_id)


peft_config = LoraConfig(
    lora_alpha=32,
    lora_dropout=0.05,
    r=16,
    bias="none",
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    task_type="CAUSAL_LM",
)
peft_model = get_peft_model(model, peft_config)

training_args = SFTConfig(
    output_dir="qwen2-7b-instruct-trl-sft-MathVerse-adamw-ConstantLR-LR2e5-lora-v2",  # Directory to save the model
    num_train_epochs=15,  # Number of training epochs
    per_device_train_batch_size=4,  # Batch size for training
    per_device_eval_batch_size=4,  # Batch size for evaluation
    gradient_accumulation_steps=8,  # Steps to accumulate gradients
    gradient_checkpointing_kwargs={"use_reentrant": False},  # Options for gradient checkpointing
    max_seq_length=128,

    # Optimizer and scheduler settings
    optim="adamw_torch",  # Optimizer type
    lr_scheduler_type="constant",
    learning_rate=2e-5,  # Learning rate for training
    weight_decay=0.1,
    # Logging and evaluation
    logging_steps=10,  # Steps interval for logging
    eval_steps=10,  # Steps interval for evaluation
    eval_strategy="no",  # Strategy for evaluation
    save_strategy="steps",  # Strategy for saving the model
    save_steps=50,  # Steps interval for saving
    # Mixed precision and gradient settings
    bf16=True,  # Use bfloat16 precision
    max_grad_norm=0.3,  # Maximum norm for gradient clipping
    warmup_ratio=0.03,  # Ratio of total steps for warmup
    # Hub and reporting
    #push_to_hub=True,  # Whether to push model to Hugging Face Hub
    report_to="tensorboard",  # Reporting tool for tracking metrics
    seed=42,
    data_seed=42,
    disable_tqdm=False,
    remove_unused_columns=False,

    # Multi-GPU specific settings
    # ddp_find_unused_parameters=False,  # Optimize DDP performance
    # dataloader_num_workers=4,  # Parallelize data loading
    # dataloader_pin_memory=True,
)

def collate_fn(examples):
    # Extract images first
    images = [ex["image"] for ex in examples]
    
    # Apply chat template to messages only
    texts = [processor.apply_chat_template(ex["messages"], tokenize=False)
             for ex in examples]

    # Process with images
    #batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    batch = processor(
        text=texts, 
        images=images, 
        return_tensors="pt", 
        padding=True,
        max_pixels=512*512,  # Add this to limit image tokens
    )
    # Create labels
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    batch["labels"] = labels
    return batch


# trackio.init(
#     project="qwen2-2b-instruct-trl-sft-MathVerse-v1",
#     name="qwen2-2b-instruct-trl-sft-MathVerse-v1",
#     config=training_args,
#     space_id=training_args.output_dir + "-trackio"
# )

# train_dataset = Dataset.from_list(train_dataset)
# test_dataset = Dataset.from_list(test_dataset)

trainer = SFTTrainer(
    model=peft_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=collate_fn,
    dataset_text_field=None,     # ✅ disable text field expectation
    formatting_func=None,        # ✅ prevent auto formatting
    tokenizer=processor.tokenizer,
    compute_metrics=compute_metrics,
    packing=False,  # ✅ STOP TRL from calling dataset.map(tokenize
    callbacks=[ClearCacheCallback()],
    # peft_config=peft_config,
)

# start training, the model will be automatically saved to the hub and the output directory
start_time = time.time()
train_output = trainer.train()
end_time = time.time()

total_time = end_time - start_time
print(f"Total training time: {total_time/60:.2f} minutes")

 
# save model 
trainer.save_model(training_args.output_dir)
trainer.save_pretrained(training_args.output_dir)    

# set seed in train arg
# https://docs.swanlab.cn/en/examples/qwen_vl_coco.html
# https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl