# scripts/generate_reconstruction.py

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from torchvision import datasets, transforms
from model import VAE

# Config  
LATENT_DIM = int(os.getenv("LATENT_DIM", 16))
MODEL_PATH = os.getenv("MODEL_PATH", "models/vae.pt")
DEVICE     = torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Generate reconstruction + error heatmap")
    parser.add_argument("--index", type=int, default=10, help="Test set image index")
    args = parser.parse_args()
    idx = args.index

    # Load model
    vae = VAE(LATENT_DIM).to(DEVICE)
    vae.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    vae.eval()

    # Load test dataset
    ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    if idx >= len(ds):
        raise ValueError(f"--index {idx} out of range (test set has {len(ds)} images)")

    x, label = ds[idx]
    x_tensor = x.unsqueeze(0).to(DEVICE)   # (1, 1, 28, 28)

    with torch.no_grad():
        recon, _, _ = vae(x_tensor)

    original = x.squeeze().numpy()                      # (28, 28)
    reconstructed = recon.squeeze().numpy()             # (28, 28)
    error = np.abs(original - reconstructed)            # pixel-wise absolute error

    os.makedirs("results", exist_ok=True)

    # 1 — Original
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(original, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Original  (label={label})", fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"results/original_{idx}.png", dpi=150)
    plt.close()
    print(f"Saved → results/original_{idx}.png")

    # 2 — Reconstructed
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Reconstructed", fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"results/reconstructed_{idx}.png", dpi=150)
    plt.close()
    print(f"Saved → results/reconstructed_{idx}.png")

    # 3 — Error heatmap
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(error, cmap="hot", vmin=0, vmax=1)
    ax.set_title(f"Error Heatmap (max={error.max():.3f})", fontsize=10)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"results/heatmap_{idx}.png", dpi=150)
    plt.close()
    print(f"Saved → results/heatmap_{idx}.png")


if __name__ == "__main__":
    main()