"""
scripts/generate_kl_plot.py
Reads results/training_log.csv and saves KL annealing curve + per-dim KL bar chart.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import VAE

#1. Training curve 
LOG_PATH = "results/training_log.csv"
rows = list(csv.DictReader(open(LOG_PATH)))
epochs     = [int(r["epoch"])       for r in rows]
train_kl   = [float(r["train_kl"]) for r in rows]
val_kl     = [float(r["val_kl"])   for r in rows]
beta       = [float(r["beta"])      for r in rows]

fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(epochs, train_kl, label="Train KL", color="steelblue")
ax1.plot(epochs, val_kl,   label="Val KL",   color="orange", linestyle="--")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("KL Divergence (nats)")
ax1.legend(loc="upper left")

ax2 = ax1.twinx()
ax2.fill_between(epochs, beta, alpha=0.15, color="green", label="β (KL weight)")
ax2.set_ylabel("β (KL weight)"); ax2.set_ylim(0, 1.5)
ax2.legend(loc="upper right")

plt.title("KL Annealing Schedule & KL Loss")
plt.tight_layout()
out1 = "results/kl_training_curve.png"
plt.savefig(out1, dpi=150); print(f"Saved → {out1}")

# 2. Per-dimension KL bar chart 
LATENT_DIM = 16
MODEL_PATH = "models/vae.pt"
device = torch.device("cpu")

vae = VAE(LATENT_DIM).to(device)
vae.load_state_dict(torch.load(MODEL_PATH, map_location=device))
vae.eval()

ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
loader = DataLoader(ds, batch_size=512, shuffle=False)

all_mu, all_logvar = [], []
with torch.no_grad():
    for x, _ in loader:
        mu, logvar = vae.encoder(x.to(device))
        all_mu.append(mu); all_logvar.append(logvar)

mus     = torch.cat(all_mu).numpy()
logvars = torch.cat(all_logvar).numpy()
kl_per_dim = (-0.5 * (1 + logvars - mus**2 - np.exp(logvars))).mean(axis=0)

fig2, ax = plt.subplots(figsize=(10, 4))
colors = ["steelblue" if v > 0.1 else "lightgray" for v in kl_per_dim]
ax.bar(range(LATENT_DIM), kl_per_dim, color=colors)
ax.set_xticks(range(LATENT_DIM))
ax.set_xticklabels([f"z{i}" for i in range(LATENT_DIM)])
ax.set_xlabel("Latent Dimension")
ax.set_ylabel("Mean KL (nats)")
ax.set_title("KL per Latent Dimension  (grey = dead, blue = active)")
ax.axhline(0.1, color="red", linestyle="--", alpha=0.5, label="Active threshold")
ax.legend()
plt.tight_layout()

out2 = "results/kl_per_dimension.png"
plt.savefig(out2, dpi=150); print(f"Saved → {out2}")
