<div align="center">

# 🔬 VAE Latent Explorer

**A Variational Autoencoder built from scratch in PyTorch, trained on MNIST with KL annealing, and wrapped in an interactive Streamlit app for exploring the latent space.**

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-ff4b4b?style=flat-square&logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-ready-2496ed?style=flat-square&logo=docker)

</div>

---

## What This Project Does

This project implements a **Variational Autoencoder (VAE)** — a generative model that learns to compress images into a small set of meaningful numbers (the latent space), and then reconstruct them back.

The interactive Streamlit app lets you:
- **Explore** how the model organizes digits in 2D using t-SNE / PCA
- **Drag sliders** to morph digits in real time by adjusting latent dimensions
- **Compare** original images vs reconstructions side-by-side
- **Diagnose** which latent dimensions are active vs dead

---

## Results

### 📊 KL per Latent Dimension
> All **16 / 16** dimensions are active (KL > 0.1) — no posterior collapse.

![KL per Dimension](results/kl_per_dimension.png)

| Metric | Value |
|--------|-------|
| Active dimensions | **16 / 16** |
| Total KL (nats) | **22.79** |
| Most active dim | z0 (~2.25 nats) |
| Least active dim | z15 (~1.20 nats) |

---

### 🗺️ Latent Space Map (t-SNE)
> 10 clean clusters — one per digit class. Visually similar digits (3 & 8, 4 & 9) appear closest together.

![Latent Space](results/kl_training_curve.png)

---

### 🖼️ Reconstructions
> The VAE correctly reconstructs digit class, stroke thickness, and shape.

![Reconstructions](results/reconstructions.png)

---

## Project Structure

```
vae-latent-explorer/
│
├── model.py                   # VAE architecture — Encoder, Decoder, reparameterization
├── train.py                   # Training loop with KL annealing (β warm-up)
├── app.py                     # Streamlit app — 4 interactive tabs
│
├── Dockerfile                 # Python 3.11-slim + curl + deps
├── docker-compose.yml         # Service definition with healthcheck + volumes
├── .env.example               # All required environment variables
├── requirements.txt           # torch, streamlit, sklearn, plotly, matplotlib
│
├── models/
│   └── vae.pt                 # Trained model checkpoint (16 dims, 30 epochs)
│
├── results/
│   ├── training_log.csv       # epoch, reconstruction_loss, kl_divergence
│   ├── analysis.md            # Written analysis of posterior collapse
│   ├── kl_per_dimension.png   # Bar chart — active vs dead dimensions
│   ├── kl_training_curve.png  # KL annealing curve over 30 epochs
│   ├── reconstructions.png    # Grid of originals vs reconstructions
│   ├── original_10.png        # Sample original (index 10)
│   ├── reconstructed_10.png   # Sample reconstruction (index 10)
│   └── heatmap_10.png         # Pixel error heatmap (index 10)
│
└── scripts/
    ├── generate_reconstruction.py   # CLI: --index N → 3 output PNGs
    └── generate_kl_plot.py          # CLI: → kl_per_dimension.png
```

---

## Architecture

```
Input Image (28×28)
      │
      ▼
  ┌─────────────────────────────────────┐
  │           ENCODER                   │
  │  Flatten → Linear(784→512) → ReLU  │
  │         → Linear(512→256) → ReLU   │
  │         → μ head  (256→16)         │
  │         → logσ² head (256→16)      │
  └─────────────────────────────────────┘
      │           │
      μ         logσ²
      │           │
      └─────┬─────┘
            │  Reparameterize
            │  z = μ + ε · σ   (ε ~ N(0,1))
            │
      ▼
  ┌─────────────────────────────────────┐
  │           DECODER                   │
  │  Linear(16→256) → ReLU             │
  │  Linear(256→512) → ReLU            │
  │  Linear(512→784) → Sigmoid         │
  │  Reshape → (28×28)                 │
  └─────────────────────────────────────┘
      │
      ▼
Reconstructed Image (28×28)
```

**Loss Function:**
```
Total Loss = Reconstruction Loss (BCE) + β × KL Divergence

KL = -0.5 × Σ(1 + logσ² - μ² - σ²)
β  = min(1.0, epoch / 10)   ← KL annealing schedule
```

---

## Quickstart — Run with Docker ⭐ Recommended

The trained model (`models/vae.pt`) is already included in the repo — **no training needed**.
Just clone and run — a single command is all it takes.

**1. Clone the repo**
```bash
git clone https://github.com/vikram0678/vae-latent-explorer.git
cd vae-latent-explorer
```

**2. Copy environment file**
```bash
cp .env.example .env
```

**3. Build and run**
```bash
docker compose up --build
```

**4. Open the app**
```
http://localhost:8501
```

**5. Check health**
```bash
docker compose ps
# Should show: (healthy)
```

> MNIST data (~63MB) downloads automatically on first run. No manual steps needed.

---

## Quickstart — Run Locally (Without Docker)

**1. Clone the repo**
```bash
git clone https://github.com/vikram0678/vae-latent-explorer.git
cd vae-latent-explorer
```

**2. Create virtual environment**
```bash
python -m venv vae-env

# Mac/Linux
source vae-env/bin/activate

# Windows
vae-env\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Launch the app** *(model already included in repo)*
```bash
streamlit run app.py
```
Open **http://localhost:8501**

> Optionally retrain from scratch: `python train.py`
> Optionally regenerate plots: `python scripts/generate_kl_plot.py`

---

## Streamlit App — 4 Tabs

### 🗺️ Latent Space Map
Projects all test-set μ vectors into 2D using **t-SNE** or **PCA**.
Points are coloured by digit class. Switch between projections and filter digits interactively.

### 🎛️ Dimension Sliders
Seed from any digit's mean latent code, then drag any of the 16 sliders.
The decoder updates the output image in real time — watch the digit morph as you move a single dimension.

### 🖼️ Reconstruction Viewer
Pick a digit class and sample index. See the **original** image alongside the **VAE reconstruction**.
A μ vector bar chart shows how the image is encoded in latent space.

### 📊 KL per Dimension
Bar chart of mean KL divergence per latent dimension across the full test set.
Blue bars = active dimensions (KL > 0.1). Grey bars = dead dimensions (ignored by model).

---

## CLI Scripts

**Generate reconstruction + heatmap for any test image:**
```bash
python scripts/generate_reconstruction.py --index 42
# Saves: results/original_42.png
#        results/reconstructed_42.png
#        results/heatmap_42.png
```

**Generate KL per dimension chart:**
```bash
python scripts/generate_kl_plot.py
# Saves: results/kl_per_dimension.png
#        results/kl_training_curve.png
```

---

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Dataset | MNIST |
| Latent dimensions | 16 |
| Batch size | 128 |
| Epochs | 30 |
| Optimizer | Adam (lr = 1e-3) |
| KL annealing epochs | 10 |
| Reconstruction loss | Binary Cross-Entropy |

---

## Key Concepts

**Reparameterization Trick** — Allows backpropagation through the stochastic sampling step by separating the randomness (ε) from the learnable parameters (μ, σ).

**KL Annealing** — Starts training with β = 0 (pure reconstruction) and gradually increases to β = 1. Prevents the KL term from overwhelming the model before it has learned anything useful.

**Posterior Collapse** — A failure mode where the decoder ignores the latent code entirely. KL drops to zero and the latent space has no structure. See `results/analysis.md` for a full write-up.

---

## Tech Stack

| Role | Library |
|------|---------|
| Model | PyTorch |
| App | Streamlit |
| Charts | Plotly, Matplotlib |
| Dimensionality reduction | scikit-learn (t-SNE, PCA) |
| Container | Docker + Docker Compose |

---

<div align="center">
Built as part of a generative modeling project — exploring VAE interpretability through interactive visualization.
</div>