import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from torch.utils.tensorboard import SummaryWriter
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
import wandb                     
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

from torch.optim import Muon, AdamW, Optimizer
from evaluate import load
from torch.nn.utils import parameters_to_vector

wandb.init(project="hybrid_muon_adamw_6e5_4e5")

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

def split_muon_adamw_params(model):
    muon_params, adamw_params = [], []
    for n, p in model.named_parameters():
        if p.requires_grad and p.ndim == 2:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


class HybridOptimizer(Optimizer):
    """
    Wrapper that combines Muon (for 2D params) and AdamW (for non-2D params).
    """
    def __init__(self, muon_optimizer, adamw_optimizer):
        self.muon_optimizer = muon_optimizer
        self.adamw_optimizer = adamw_optimizer
        
        # Collect all param groups for Optimizer base class
        param_groups = []
        if self.muon_optimizer is not None:
            param_groups.extend(self.muon_optimizer.param_groups)
        if self.adamw_optimizer is not None:
            param_groups.extend(self.adamw_optimizer.param_groups)
        
        # Initialize parent class with empty defaults (we manage state in child optimizers)
        self.param_groups = param_groups
        self.state = {}
        self.defaults = {}
    
    def step(self, closure=None):
        """Step both optimizers."""
        loss = None
        if self.muon_optimizer is not None:
            loss = self.muon_optimizer.step(closure)
        if self.adamw_optimizer is not None:
            loss = self.adamw_optimizer.step(closure)
        return loss
    
    def zero_grad(self, set_to_none=True):
        """Zero gradients for both optimizers."""
        if self.muon_optimizer is not None:
            self.muon_optimizer.zero_grad(set_to_none=set_to_none)
        if self.adamw_optimizer is not None:
            self.adamw_optimizer.zero_grad(set_to_none=set_to_none)
    
    def state_dict(self):
        """Return combined state dict."""
        state = {
            'muon': self.muon_optimizer.state_dict() if self.muon_optimizer else None,
            'adamw': self.adamw_optimizer.state_dict() if self.adamw_optimizer else None,
        }
        return state
    
    def load_state_dict(self, state_dict):
        """Load combined state dict."""
        if self.muon_optimizer is not None and 'muon' in state_dict and state_dict['muon']:
            self.muon_optimizer.load_state_dict(state_dict['muon'])
        if self.adamw_optimizer is not None and 'adamw' in state_dict and state_dict['adamw']:
            self.adamw_optimizer.load_state_dict(state_dict['adamw'])

class HybridOptimizerWithLogging(HybridOptimizer):
    def __init__(self, muon_optimizer, adamw_optimizer, writer=None, print_every=10):
        super().__init__(muon_optimizer, adamw_optimizer)
        self.writer = writer
        self.prev_params = {}
        self.print_every = print_every
        self._step_count = 0

    def _compute_rms_stats(self, param):
        data = param.data
        grad = param.grad
        
        if grad is None:
            return None

        rms_w = torch.sqrt(torch.mean(data ** 2)).item()
        rms_g = torch.sqrt(torch.mean(grad ** 2)).item()

        if param in self.prev_params:
            update = data - self.prev_params[param]
            rms_u = torch.sqrt(torch.mean(update ** 2)).item()
            step_ratio = rms_u / (rms_w + 1e-12)
        else:
            rms_u = float('nan')
            step_ratio = float('nan')

        # save for next call
        self.prev_params[param] = data.clone().detach()

        return rms_w, rms_g, rms_u, step_ratio

    def step(self, closure=None):
        loss = super().step(closure)
        self._step_count += 1
        
        muon_stats = []
        adamw_stats = []

        # Collect stats
        for group in self.param_groups:
            for param in group['params']:
                stats = self._compute_rms_stats(param)
                if stats is None:
                    continue
                
                if param.ndim == 2:  # Muon parameters
                    muon_stats.append(stats)
                else:
                    adamw_stats.append(stats)

        # ✅ Aggregate and print (every N steps)
        if self._step_count % self.print_every == 0:
            def mean(vals): 
                return sum(vals) / len(vals) if vals else float("nan")

            def unpack(vs, i): 
                return [v[i] for v in vs] if vs else []

            # Muon
            m_w = mean(unpack(muon_stats, 0))
            m_g = mean(unpack(muon_stats, 1))
            m_u = mean(unpack(muon_stats, 2))
            m_sr = mean(unpack(muon_stats, 3))

            # AdamW
            a_w = mean(unpack(adamw_stats, 0))
            a_g = mean(unpack(adamw_stats, 1))
            a_u = mean(unpack(adamw_stats, 2))
            a_sr = mean(unpack(adamw_stats, 3))

            print(
                f"\n>>> Step {self._step_count} Optimizer Stats\n"
                f"Muon   - W: {m_w:.3e}, G: {m_g:.3e}, U: {m_u:.3e}, StepRatio: {m_sr:.3e}\n"
                f"AdamW  - W: {a_w:.3e}, G: {a_g:.3e}, U: {a_u:.3e}, StepRatio: {a_sr:.3e}\n"
            )
            wandb.log({
                "muon/rms_w": m_w,
                "muon/rms_g": m_g,
                "muon/rms_u": m_u,
                "muon/step_ratio": m_sr,
                "adamw/rms_w": a_w,
                "adamw/rms_g": a_g,
                "adamw/rms_u": a_u,
                "adamw/step_ratio": a_sr,
                "optimizer/step": self._step_count,
            })

        return loss


def create_muon_optimizer(model, learning_rate, weight_decay):
    """
    Create a hybrid optimizer: Muon for 2D parameters (weights), AdamW for others.
    """
    muon_params = []
    adamw_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # Muon ONLY supports exactly 2D parameters (weight matrices in linear layers)
        if param.ndim == 2:
            muon_params.append((name, param))
        else:
            # Use AdamW for non-2D parameters (biases, layer norms, embeddings, convolutions)
            adamw_params.append((name, param))
    
    # Print diagnostic info
    print(f"\n{'='*60}")
    print(f"Optimizer Configuration:")
    print(f"{'='*60}")
    print(f"Muon parameters: {len(muon_params)} (2D weight matrices)")
    print(f"AdamW parameters: {len(adamw_params)} (1D, 3D+)")
    print(f"{'='*60}\n")
    
    # Create separate optimizers
    muon_optimizer = None
    adamw_optimizer = None
    
    if muon_params:
        muon_optimizer = Muon(
            [{
                'params': [p for n, p in muon_params],
                'names': [n for n, p in muon_params]
            }],
            lr=learning_rate,
            weight_decay=weight_decay,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw"
        )
    
    if adamw_params:
        adamw_optimizer = AdamW(
            [{
                'params': [p for n, p in adamw_params],
                'names': [n for n, p in adamw_params]
            }],
            lr=4e-5,
            weight_decay=weight_decay,
            
        )
    
    # Return hybrid optimizer wrapper
    if muon_optimizer and adamw_optimizer:
        return HybridOptimizer(muon_optimizer, adamw_optimizer)
    elif muon_optimizer:
        return muon_optimizer
    elif adamw_optimizer:
        return adamw_optimizer
    else:
        raise ValueError("No trainable parameters found!")




dataset = load_dataset("AI4Math/MathVerse", "testmini", split="testmini")

dataset = dataset.shuffle(seed=42)
split_data = dataset.train_test_split(test_size=0.30, seed=42)

train_dataset = split_data["train"]
test_dataset = split_data["test"]


# train_dataset = [format_data(sample) for sample in train_dataset]
# test_dataset = [format_data(sample) for sample in test_dataset]

train_dataset = train_dataset.map(format_data)
test_dataset = test_dataset.map(format_data)

path = "/egr/research-seit/nguy1055/Muon/qwen2-2b-instruct-trl-sft-MathVerse-v1/checkpoint-690"
model_id = "Qwen/Qwen2-VL-2B-Instruct"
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

training_args = SFTConfig(
    output_dir="qwen2-2b-instruct-trl-sft-MathVerse-muon-constantLR-LR6e5-AdamW4e5-v1",  # Directory to save the model
    num_train_epochs=5,  # Number of training epochs
    per_device_train_batch_size=4,  # Batch size for training
    per_device_eval_batch_size=4,  # Batch size for evaluation
    gradient_accumulation_steps=8,  # Steps to accumulate gradients
    gradient_checkpointing_kwargs={"use_reentrant": False},  # Options for gradient checkpointing
    max_seq_length=128,

    # Optimizer and scheduler settings
    lr_scheduler_type="constant",
    learning_rate=6e-5,  # Learning rate for training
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

    # user_prompt_end = batch["attention_mask"].argmax(dim=1)
    # for i in range(labels.size(0)):
    #     labels[i, :user_prompt_end[i]] = -100

    batch["labels"] = labels
    return batch



muon_optimizer = create_muon_optimizer(
    model, 
    learning_rate=training_args.learning_rate,
    weight_decay=training_args.weight_decay
)

#optimizers=AdamW(model.parameters(), lr=training_args.learning_rate, weight_decay=training_args.weight_decay)


writer = SummaryWriter(f"runs/{training_args.output_dir}")

hybrid_optimizer = HybridOptimizerWithLogging(muon_optimizer, None, writer)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=collate_fn,
    dataset_text_field=None,     # ✅ disable text field expectation
    formatting_func=None,        # ✅ prevent auto formatting
    tokenizer=processor.tokenizer,
    packing=False,  # ✅ STOP TRL from calling dataset.map(tokenize
    callbacks=[ClearCacheCallback()],
    optimizers=(
        hybrid_optimizer,
        None)
)


# start training, the model will be automatically saved to the hub and the output directory
start_time = time.time()
train_output = trainer.train()
end_time = time.time()

total_time = end_time - start_time
print(f"Total training time: {total_time/60:.2f} minutes")

# Log to TensorBoard
writer.add_scalar("Time/total_training_minutes", total_time / 60, 0)
writer.flush()


# save model 
trainer.save_model(training_args.output_dir)


