import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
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
from tqdm import tqdm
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

from PIL import Image
from io import BytesIO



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

# v2: {'train_runtime': 3875.2611, 'train_samples_per_second': 3.558, 'train_steps_per_second': 0.112, 'train_loss': 0.04046258052875256, 'epoch': 5.0}

# https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl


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

def extract_pil_images(messages):
    imgs = []
    for msg in messages:
        for c in msg["content"]:
            if c.get("type") == "image" and c.get("image") is not None:
                img_dict = c["image"]
                if isinstance(img_dict, dict) and "bytes" in img_dict:
                    img = Image.open(BytesIO(img_dict["bytes"])).convert("RGB")
                    imgs.append({"type": "image", "image": img})
    return imgs

def generate_text_from_sample(model, processor, sample, max_new_tokens=256, device="cuda"):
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

def generate_batch(model, processor, batch_samples, max_new_tokens=256, device="cuda"):
    """Generate predictions for a batch of samples."""
    texts = []
    image_inputs_all = []

    for sample in batch_samples:
        text_input = processor.apply_chat_template(
            sample['messages'][1:2],
            tokenize=False,
            add_generation_prompt=True
        )
        texts.append(text_input)

        image_inputs, _ = process_vision_info(sample['messages'])
        image_inputs_all.append(image_inputs)

    # Processor handles multi-image batching automatically
    model_inputs = processor(
        text=texts,
        images=image_inputs_all,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)

    # Trim the input prompt from the generated IDs
    trimmed_ids = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    outputs = processor.batch_decode(trimmed_ids,
                                     skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
    return outputs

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
                        "image":sample["image"]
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
    formatted["images"] = [sample["image"]]
    return formatted
set_seed(42)  

dataset = load_dataset("AI4Math/MathVerse", "testmini", split="testmini")

dataset = dataset.shuffle(seed=42)
split_data = dataset.train_test_split(test_size=0.30, seed=42)

test_dataset = split_data["test"]

test_dataset = [format_data(sample) for sample in test_dataset]
  
# test_dataset = test_dataset.map(format_data)

#print(test_dataset[0]["messages"][1]["content"])

path = "/egr/research-seit/nguy1055/Muon/qwen2-2b-instruct-trl-sft-MathVerse-muon-constantLR-LR2e5-AdamW4e5-v1/checkpoint-435"

model_id = "Qwen/Qwen2-VL-2B-Instruct"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    path,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

processor = Qwen2VLProcessor.from_pretrained(model_id)

#print(generate_text_from_sample(model, processor, test_dataset[0]))

'''
model.eval()
correct = 0
total = 0

for i, sample in enumerate(test_dataset):
    try:
        pred = generate_text_from_sample(model, processor, sample)
        pred_clean = extract_answer(pred)

        gt = sample["messages"][2]["content"][0]["text"]
        gt_clean = extract_answer(gt)
        # print("pred_clean", pred_clean)
        # print("gt_clean", gt_clean)

        if pred_clean == gt_clean or gt_clean in pred_clean:
            correct += 1

        total += 1

        if i % 20 == 0:
            print(f"[{i}/{len(test_dataset)}] Accuracy so far: {correct/total:.4f}")

    except Exception as e:
        print(f"Error at sample {i}: {e}")

final_acc = correct / total if total > 0 else 0
print(f"✅ Final Accuracy: {final_acc:.4f}  ({correct}/{total})")
'''
model.eval()
correct = 0
total = 0
batch_size = 16  # you can tune this based on GPU memory

for i in tqdm(range(0, len(test_dataset), batch_size)):
    batch_samples = test_dataset[i : i + batch_size]

    try:
        predictions = generate_batch(model, processor, batch_samples)
    except Exception as e:
        print(f"Batch error at {i}: {e}")
        continue

    for pred, sample in zip(predictions, batch_samples):
        pred_clean = extract_answer(pred)
        gt_clean = extract_answer(sample["messages"][2]["content"][0]["text"])

        if pred_clean == gt_clean or gt_clean in pred_clean:
            correct += 1
        total += 1

    if total > 0 and i % (batch_size * 5) == 0:
        print(f"Accuracy so far: {correct/total:.4f}")

final_acc = correct / total if total > 0 else 0
print(f"\n✅ Final Accuracy: {final_acc:.4f} ({correct}/{total})")

# handle edge case + test model
# adamw linear lr
#435: 0.7022  (830/1182)
#400: 0.7014  (829/1182)
#350:  0.7140  (844/1182)
#300: 0.7039  (832/1182)
#250: 0.6827  (807/1182)
#200: 0.6396  (756/1182)
#150:  0.5888  (696/1182)
#100:  0.4772  (564/1182)
#50: 0.3689  (436/1182)



# adamw/muon constant lr 2e5
#435: 0.7768  (918/1182) | 0.6930 (808/1166)
#400: 0.7851  (928/1182) | 0.6540  (773/1182)
#350: 0.7707  (911/1182) | 0.5956  (704/1182)
#300: 0.7200  (851/1182) | 0.5186  (613/1182)
#250:  0.6920  (818/1182) | 0.4002  (473/1182) 
#200: 0.5745  (679/1182) | 0.3486  (412/1182)
#150: 0.4738  (560/1182) | 0.2953  (349/1182)
#100: 0.3054  (361/1182) | 0.2327  (275/1182)
#50: 0.1819  (215/1182) | 0.1430  (169/1182)

# Adamw-constantLR-LR4e5-v1
#435:  0.8530 (940/1102
#400:   0.8367 (922/1102)
#350:   0.8022 (884/1102)
#300:  0.8067 (889/1102)
#250:  0.7568 (834/1102)   
#200: : 0.6960 (767/1102)
#150:  0.5853 (645/1102)
#100:    0.4093 (451/1102)
#50:   0.2604 (287/1102)

# Adamw-constantLR-LR8e5-v1
#435:   0.8591 (1004/1166)
#400:   0.8385 (924/1102)
#350:   0.7642 (891/1166)
#300:   0.7686 (847/1102)
#250:  0.7015 (818/1166)
#200: 0.5808 (640/1102)
#150:  0.5360 (625/1166)
#100:    0.3430 (378/1102)
#50:  0.2015 (235/1166)


# Muon-constantLR-LR4e5-v1
#435:   0.8285 (913/1102)
#400:  0.8149 (898/1102)
#350:   0.8067 (889/1102)
#300:  0.7755 (867/1118)
#250:     0.7245 (810/1118)
#200: 0.6082 (680/1118)
#150:  0.4517 (505/1118)
#100:   0.3104 (347/1118)
#50:  0.2087 (230/1102)

# Muon-constantLR-LR6e5-v1
#435:  0.8385 (924/1102)
#400:  0.8530 (940/1102)
#350: 0.8303 (915/1102)
#300:  0.7931 (874/1102)
#250:    0.7532 (830/1102)
#200: 0.7205 (794/1102)
#150:  0.5853 (645/1102)
#100:  0.4247 (468/1102)
#50:  0.2223 (245/1102)

# Muon-constantLR-LR8e5-v1
#435: 0.8551 (956/1118)
#400:  0.8614 (963/1118)
#350:  0.8301 (928/1118)
#300: 0.7979 (892/1118)
#250:   0.7585 (848/1118)
#200: 0.7227 (808/1118)
#150:  0.6342 (709/1118)
#100:   0.4767 (533/1118)
#50:   0.2504 (280/1118)