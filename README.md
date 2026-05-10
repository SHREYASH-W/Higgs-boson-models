# HIGGS Boson Classification — Deep Ensemble Pipeline

> Distinguishing Higgs boson signal events from background noise using a full stacking ensemble of deep neural networks and gradient boosted trees on the UCI HIGGS dataset (11M rows).

---

## Dataset

| Property | Details |
|---|---|
| **Source** | UCI ML Repository — Daniel Whiteson, UC Irvine Physics |
| **Paper** | Baldi et al., *Nature Communications* 5, 2014 |
| **Total rows** | 11,000,000 (Monte Carlo simulations) |
| **Task** | Binary classification — signal (1) vs background (0) |
| **Features** | 28 total: 21 low-level + 7 high-level |
| **Test set** | Last 500,000 rows (fixed by dataset convention) |
| **Metric** | ROC-AUC |

### Features

**21 Low-Level Features** — raw kinematic measurements from particle detectors:

| Feature | Description |
|---|---|
| `lepton_pt` | Lepton transverse momentum |
| `lepton_eta` | Lepton pseudorapidity |
| `lepton_phi` | Lepton azimuthal angle |
| `missing_energy_mag` | Missing transverse energy magnitude |
| `missing_energy_phi` | Missing energy azimuthal angle |
| `jet{1–4}_pt` | Transverse momentum of jets 1–4 |
| `jet{1–4}_eta` | Pseudorapidity of jets 1–4 |
| `jet{1–4}_phi` | Azimuthal angle of jets 1–4 |
| `jet{1–4}_btag` | B-tagging discriminant for jets 1–4 |

**7 High-Level Features** — physicist-derived discriminants:
`m_jj`, `m_jjj`, `m_lv`, `m_jlv`, `m_bb`, `m_wbb`, `m_wwbb`

> The core motivation of the original paper is to use deep learning to learn these high-level features automatically from low-level inputs, removing the need for manual feature engineering by physicists.

---

## Data Splits

```
Total       : 11,000,000 rows
Train       :  2,000,000 rows
Validation  :    200,000 rows
Test        :    500,000 rows  (last 500K — fixed)
```

---

## Pipeline Overview

```
Raw CSV (11M rows)
       │
       ├─ Stage 0: Physics Feature Engineering  (84 engineered features)
       │
       ├─ Stage 1: Denoising Autoencoder        (64 latent features)
       │
       ├─ Assemble enriched matrix              (148 features total)
       │
       └─ Stage 2: Train 5 Base Models
              ├─ Model A: FT-Transformer
              ├─ Model B: Deep Residual MLP + SWA
              ├─ Model C: LightGBM
              ├─ Model D: XGBoost
              └─ Model E: CatBoost
                     │
                     └─ Stage 3: Stacking Ensemble
                            ├─ Meta-learner (Logistic Regression)
                            ├─ Optimal linear blend (random search)
                            └─ Final: 0.5 × meta + 0.5 × blend
```

---

## Stage 0 — Physics Feature Engineering

Hand-crafted features motivated by particle physics:

| Feature Group | Count | Description |
|---|---|---|
| Jet-jet ΔR, Δη, Δφ | 18 | Angular separations between all jet pairs |
| Lepton-jet ΔR, Δη, Δφ | 12 | Angular separations between lepton and each jet |
| HT, sum jet pT | 2 | Total hadronic activity |
| Jet pT fractions | 4 | Each jet's share of total pT |
| Leading/subleading pT | 3 | Sorted jet momenta and ratio |
| pT asymmetries | 6 | Momentum balance between jet pairs |
| MET ratios | 3 | Missing energy relative to HT and lepton pT |
| B-tagging products | 4 | Combined b-tag signals |
| Eta statistics | 4 | Mean, std, max, min across all jets + lepton |

**Total: 84 engineered features** (on top of the original 28)

---

## Stage 1 — Denoising Autoencoder

A denoising autoencoder is trained on the 21 low-level features to extract compressed latent representations that capture underlying physics structure.

```
Architecture:
  Encoder: Linear(21→256) → SiLU → BN → Linear(256→128) → SiLU → BN → Linear(128→64) → SiLU
  Decoder: Linear(64→128) → SiLU → BN → Linear(128→256) → SiLU → BN → Linear(256→21)

Training:
  Noise std : 0.15 (Gaussian corruption)
  Epochs    : 30
  Batch size: 8192
  Optimizer : AdamW (lr=1e-3, wd=1e-4)
  Scheduler : CosineAnnealingLR
  Loss      : MSE reconstruction
```

The 64-dimensional latent vectors are concatenated with the 84 engineered features, yielding a **148-dimensional enriched feature matrix** for all downstream models.

---

## Stage 2 — Base Models

### Model A — FT-Transformer

A Feature Tokenizer Transformer adapted for tabular data. Each of the 148 input features is projected into a token embedding, a [CLS] token is prepended, and a standard Transformer encoder processes the token sequence. The [CLS] output is passed to a classification head.

```
d_token               : 192
n_heads               : 8
n_layers              : 4
d_ffn_mult            : 2   (FFN dim = 384)
Dropout               : 0.10
Gradient checkpointing: True  (saves ~600 MiB VRAM)

Training:
  Epochs     : 50  (SWA from epoch 35)
  Batch size : 1024
  Grad accum : 4   (effective batch = 4096)
  Optimizer  : AdamW (lr=3e-4, wd=1e-4)
  Scheduler  : CosineAnnealingWarmRestarts (T_0=10)
  SWA lr     : 1e-4
  Label smooth: 0.02
  Patience   : 10
  AMP        : FP16
  Params     : ~1.26M
```

**Why FT-Transformer?** Attention mechanisms allow the model to learn feature interactions dynamically, rather than relying on fixed hand-crafted combinations. This is especially powerful for tabular physics data where jet-lepton correlations matter.

---

### Model B — Deep Residual MLP + SWA

A deep stack of residual blocks with LayerNorm and GELU activations, trained with Stochastic Weight Averaging for improved generalization.

```
Architecture:
  Input projection : Linear(148→1024) → LayerNorm → GELU
  Residual blocks  : 8 × ResBlock(1024)
      Each block   : LayerNorm → Linear(1024→2048) → GELU → Dropout → Linear(2048→1024) → Dropout
  Head             : LayerNorm → Linear(1024→256) → GELU → Dropout → Linear(256→1)

Training:
  Epochs     : 50  (SWA from epoch 35)
  Batch size : 4096
  Optimizer  : AdamW (lr=1e-3, wd=1e-4)
  Scheduler  : CosineAnnealingWarmRestarts
  SWA lr     : 1e-4
  Label smooth: 0.02
  Patience   : 10
  AMP        : FP16
  Params     : ~35M
```

**Why SWA?** Stochastic Weight Averaging averages model weights across the final training epochs, finding flatter loss minima that generalize better than a single checkpoint.

---

### Model C — LightGBM

```
Objective       : Binary cross-entropy
Metric          : AUC
Device          : GPU
Learning rate   : 0.03
Num leaves      : 512
Feature fraction: 0.75
Bagging fraction: 0.75  (freq=5)
Max bin         : 511
Regularization  : α=0.05, λ=0.1
Rounds          : up to 2000 (early stopping = 80)
```

---

### Model D — XGBoost

```
Max depth        : 6
Learning rate    : 0.03
Subsample        : 0.75
Colsample bytree : 0.75
Tree method      : hist + CUDA
Regularization   : α=0.05, λ=0.1
Rounds           : up to 2000 (early stopping = 80)
```

---

### Model E — CatBoost

```
Depth            : 8
Learning rate    : 0.03
L2 leaf reg      : 3
Bootstrap        : Bernoulli (subsample=0.75)
Task type        : GPU
Iterations       : up to 2000 (early stopping = 80)
```

---

## Stage 3 — Stacking Ensemble

Two complementary ensemble strategies are combined:

**Meta-learner:** A Logistic Regression trained on the 5 out-of-fold validation predictions. Learns optimal linear combinations of base model outputs.

**Blend search:** 5,000 random Dirichlet-sampled weight vectors are evaluated on the validation set and the best-performing weights are selected.

**Final prediction:**
```
final = 0.5 × meta_prediction + 0.5 × blend_prediction
```

---

## Training Configuration

| Component | Value |
|---|---|
| Train rows | 2,000,000 |
| Val rows | 200,000 |
| Test rows | 500,000 |
| Loss | BCE with label smoothing (ε=0.02) |
| Gradient clipping | 1.0 (all NN models) |
| Mixed precision | FP16 AMP |
| Device | NVIDIA P100 (16 GB) |

---

## Requirements

```
torch==2.2.0+cu121
numpy<2.0
pandas
scikit-learn
lightgbm
xgboost
catboost
```

---

## Expected Results

| Model | Test AUC |
|---|---|
| FT-Transformer | ~0.830 |
| Deep Res-MLP | ~0.832 |
| LightGBM | ~0.836 |
| XGBoost | ~0.835 |
| CatBoost | ~0.837 |
| Meta-learner | ~0.840 |
| Blend | ~0.841 |
| **Final Ensemble** | **~0.842** |

> Results will vary slightly due to random seeds and early stopping.
> Benchmark from original paper (5-layer NN): ~0.880 on full 10.5M training set. Our pipeline uses only 2M rows.

---

## References

- Baldi, P., Sadowski, P., & Whiteson, D. (2014). *Searching for Exotic Particles in High-energy Physics with Deep Learning*. Nature Communications, 5.
- Gorishniy, Y. et al. (2021). *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer). NeurIPS 2021.
- Izmailov, P. et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization* (SWA). UAI 2018.

## Environment & Platform Setup

### Minimum Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | 12 GB VRAM (NVIDIA, CC ≥ 6.0) | 16 GB (P100 / V100 / A100) |
| RAM | 16 GB | 29 GB |
| Disk | 8 GB free | 15 GB free |
| CUDA | 11.8+ | 12.1 |

> **CPU-only is not recommended.** Tree models fall back to CPU but NN training will be 10–20× slower.

---

### Platform 1 — Kaggle (recommended, free P100)

Kaggle provides a free 16 GB P100 GPU with up to 12 hours per session.

**Step 1 — Get the dataset**

Add via: *Notebook Settings → Add Data → search "higgs uci erikbiswas"*

**Step 2 — Enable GPU**

*Settings (right sidebar) → Accelerator → GPU P100*

**Step 3 — First cell (run every session)**

Kaggle resets pip installs on every kernel restart, so this must be the very first cell:

```python
import subprocess, os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

subprocess.run([
    "pip", "install", "torch==2.2.0+cu121",
    "--index-url", "https://download.pytorch.org/whl/cu121", "-q"
])
subprocess.run(["pip", "install", "numpy<2.0", "-q"])

print("Setup done — restart kernel now, then run remaining cells.")
```

**Step 4** — Restart kernel, then run all remaining cells.

**Step 5 — Verify**

```python
import torch, numpy as np
print(f"torch  : {torch.__version__}")               # 2.2.0+cu121
print(f"numpy  : {np.__version__}")                  # 1.x.x
print(f"GPU    : {torch.cuda.get_device_name(0)}")   # Tesla P100-PCIE-16GB
print(f"CC     : {torch.cuda.get_device_capability(0)}")  # (6, 0)
```

**Step 6 — CSV path**

```python
CSV_PATH = "/kaggle/input/higgs-uci-dataset/HIGGS.csv"
```

---

### Platform 2 — Google Colab (free T4)

Colab provides a free T4 GPU (16 GB). Environment resets every reconnect.

**Step 1 — Enable GPU**

*Runtime → Change runtime type → T4 GPU*

**Step 2 — Download dataset**

```python
# Option A: via Kaggle API
!pip install kaggle -q
from google.colab import files
files.upload()  # upload your kaggle.json API key

!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d erikbiswas/higgs-uci-dataset --unzip -p /content/
```

```python
# Option B: if HIGGS.csv is already in Google Drive
from google.colab import drive
drive.mount('/content/drive')
# file at: /content/drive/MyDrive/HIGGS.csv
```

**Step 3 — Install dependencies**

```python
import subprocess, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

subprocess.run([
    "pip", "install", "torch==2.2.0+cu121",
    "--index-url", "https://download.pytorch.org/whl/cu121", "-q"
])
subprocess.run(["pip", "install", "numpy<2.0", "lightgbm", "xgboost", "catboost", "-q"])
```

Restart runtime: *Runtime → Restart session*

**Step 4 — CSV path**

```python
CSV_PATH = "/content/HIGGS.csv"
# or: CSV_PATH = "/content/drive/MyDrive/HIGGS.csv"
```

**Colab notes:**
- Free tier disconnects after ~90 min of inactivity — keep the tab open
- Runtime resets wipe all installed packages — always rerun the install cell first
- Colab Pro/Pro+ gives longer runtimes and A100 access (recommended for full runs)

---

### Platform 3 — Local Machine

**Requirements:** NVIDIA GPU ≥ 12 GB VRAM, Compute Capability ≥ 6.0, CUDA Toolkit 11.8 or 12.1, Python 3.9–3.11

**Step 1 — Create conda environment**

```bash
conda create -n higgs python=3.10 -y
conda activate higgs
```

**Step 2 — Install PyTorch**

```bash
# CUDA 12.1
pip install torch==2.2.0+cu121 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch==2.2.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

**Step 3 — Install remaining packages**

```bash
pip install "numpy<2.0" pandas scikit-learn lightgbm xgboost catboost
```

**Step 4 — Download dataset**

```bash
pip install kaggle
# place kaggle.json in ~/.kaggle/
kaggle datasets download -d erikbiswas/higgs-uci-dataset --unzip -p ./data/
```

**Step 5 — CSV path**

```python
CSV_PATH = "./data/HIGGS.csv"
```

**Step 6 — Run**

```bash
python higgs_pipeline.py
```

---

### Platform Comparison

| Feature | Kaggle | Colab Free | Colab Pro | Local |
|---|---|---|---|---|
| GPU | P100 16 GB | T4 16 GB | A100 40 GB | Your GPU |
| Cost | Free | Free | ~$10/mo | Hardware |
| Session limit | 12 hours | ~90 min active | Longer | Unlimited |
| Dataset access | Built-in | Manual download | Manual download | Manual download |
| Env persistence | Resets on restart | Resets always | Resets always | Persistent |
| Recommended | ✅ Best for this project | ⚠️ Risky (timeout) | ✅ Good | ✅ Best long-term |

---

### requirements.txt

```
torch==2.2.0+cu121
numpy<2.0
pandas>=1.5.0
scikit-learn>=1.2.0
lightgbm>=4.0.0
xgboost>=2.0.0
catboost>=1.2.0
```

Install with:

```bash
pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121
```

---
