# Muon vs AdamW: Full Finetuning and LoRa SFT on MathVerse

Each Pythom files contain configuration for AdamW and Muon SFT.
# 🛠️ Installation Instructions

Follow the steps below to set up the environment for training and running Qwen2-VL models.

---

## 1️⃣ Create the Conda Environment

```bash
conda create -n qwen2vl python=3.10 -y
conda activate qwen2vl
```

## 2️⃣ Install PyTorch With CUDA Support

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 3️⃣ Install All Python Dependencies

```bash
pip install -r requirements.txt
```


## Ablation Study: AdamW vs Muon Learning Rates  
**Qwen2-VL-2B VLM Full Finetuning**

The table below reports the best test accuracy (%) across different learning rate configurations.  
- 🔵 **Blue** = Best AdamW-only configuration  
- 🔴 **Red** = Best Muon configuration  

---

| **AdamW LR**        | **W/o Muon** | **muon_lr = 8e-5** | **muon_lr = 6e-5** | **muon_lr = 4e-5** | **muon_lr = 2e-5** |
|---------------------|--------------|---------------------|---------------------|---------------------|---------------------|
| `adamw_lr = 2e-5`   | 0.7851       | 0.8614            | 0.8530              | 0.8285              | 0.6930              |
| `adamw_lr = 4e-5`   | 0.8530       | **0.8640 🔴**       | 0.8521              | 0.8312              | 0.6652              |
| `adamw_lr = 6e-5`   | 0.8412       | 0.8457              | 0.8557              | 0.8367              | 0.6597              |
| `adamw_lr = 8e-5`   | **0.8591 🔵**| 0.8485              | 0.8385              | 0.8321              | 0.6661              |

---