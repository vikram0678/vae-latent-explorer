"""
train.py — Train VAE on MNIST with KL annealing.
Saves: models/vae.pt, results/training_log.csv
"""
import csv
import os
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import VAE, vae_loss

# Config 
LATENT_DIM = int(os.getenv("LATENT_DIM", 16))
BATCH_SIZE = 128
EPOCHS     = 30
LR         = 1e-3
KL_WARMUP  = 10
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.getenv("MODEL_PATH", "models/vae.pt")
LOG_PATH   = "results/training_log.csv"


def kl_weight(epoch: int) -> float:
    return min(1.0, epoch / KL_WARMUP)


def get_loader(train: bool) -> DataLoader:
    ds = datasets.MNIST(
        "data", train=train, download=True,
        transform=transforms.ToTensor()
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=train, num_workers=2, pin_memory=True)


def train():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_loader = get_loader(train=True)
    val_loader   = get_loader(train=False)

    model = VAE(LATENT_DIM).to(DEVICE)
    opt   = Adam(model.parameters(), lr=LR)

    log_rows = []
    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        beta = kl_weight(epoch)

        # Train 
        model.train()
        t_recon = t_kl = 0.0
        for x, _ in train_loader:
            x = x.to(DEVICE)
            opt.zero_grad()
            recon, mu, logvar = model(x)
            loss, rl, kl = vae_loss(recon, x, mu, logvar, kl_weight=beta)
            loss.backward()
            opt.step()
            t_recon += rl
            t_kl    += kl

        n = len(train_loader.dataset)
        t_recon /= n
        t_kl    /= n

        # Validate 
        model.eval()
        v_recon = v_kl = 0.0
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(DEVICE)
                recon, mu, logvar = model(x)
                loss, rl, kl = vae_loss(recon, x, mu, logvar, kl_weight=beta)
                v_recon += rl
                v_kl    += kl

        nv = len(val_loader.dataset)
        v_recon /= nv
        v_kl    /= nv

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | β={beta:.2f} | "
            f"recon={t_recon:.4f}  kl={t_kl:.4f} | "
            f"val_recon={v_recon:.4f}  val_kl={v_kl:.4f}"
        )

        # Required CSV columns: epoch, reconstruction_loss, kl_divergence
        log_rows.append({
            "epoch":                epoch,
            "reconstruction_loss":  round(t_recon, 4),
            "kl_divergence":        round(t_kl, 4),
        })

        if (t_recon + t_kl) < best_val:
            best_val = t_recon + t_kl
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✓ Saved best model")

    # Write CSV
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "reconstruction_loss", "kl_divergence"])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nDone! Model → {MODEL_PATH} | Log → {LOG_PATH}")


if __name__ == "__main__":
    train()