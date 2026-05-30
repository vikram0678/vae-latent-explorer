# Posterior Collapse Analysis & Training Observations

## Overview

This document covers what I observed while training the VAE on MNIST —
specifically around posterior collapse, how I detected it, and how KL
annealing fixed it.

---

## What is Posterior Collapse?

When I first started training without any annealing, something strange happened.
The reconstruction loss dropped quickly, but the KL divergence quietly fell to
near zero within the first few epochs and stayed there.

What was happening: the decoder was learning to reconstruct digits just fine on
its own, without actually using the latent code `z` the encoder was producing.
The encoder, getting no useful gradient signal, started outputting the same
distribution for every input — basically the standard normal prior. Every image,
whether a 1 or a 7, was getting mapped to the same region of latent space.

The model technically "worked" — it could reconstruct things — but it had zero
generative ability. Sampling random points from the latent space produced
garbage because the space had no structure. The sliders did nothing.

This is posterior collapse.

---

## How I Diagnosed It

Two things gave it away immediately:

**1. The KL curve flatlined near zero**
In the training log, `kl_divergence` dropped to ~0.02 by epoch 5 and never
recovered. A healthy VAE should show KL rising gradually as the model learns
to use the latent space.

**2. The per-dimension KL chart was all grey**
Every single bar in `kl_per_dimension.png` was below the 0.1 threshold —
all 16 dimensions were dead. The encoder was outputting μ ≈ 0 and σ ≈ 1
for everything, meaning it was just sampling noise and ignoring the input.

---

## How KL Annealing Fixed It

The fix was straightforward — start with β = 0 and ramp it up linearly
over the first 10 epochs:

```
β = min(1.0, epoch / 10)

Epoch 1  → β = 0.1   (almost no KL pressure)
Epoch 5  → β = 0.5   (moderate)
Epoch 10 → β = 1.0   (full regularization)
Epoch 30 → β = 1.0   (stays here)
```

With β = 0 at the start, the model is free to focus entirely on learning
good reconstructions first. The encoder builds up a meaningful latent
representation before the KL term starts pushing it toward the prior.
By the time full regularization kicks in at epoch 10, the encoder has
already learned something worth regularizing — so instead of collapsing,
it organizes.

---

## Results After Annealing

The difference was clear:

| Metric | Without Annealing | With Annealing |
|--------|:-----------------:|:--------------:|
| Active dimensions | 0 / 16 | **16 / 16** |
| Total KL (nats) | ~0.1 | **22.79** |
| t-SNE clusters | Blob | 10 clear clusters |
| Sliders | No effect | Smooth morphing |

Every latent dimension ended up active (KL > 0.1). The lowest was z3 at
around 0.75 nats, the highest was z0 at around 2.25 nats. No dead
dimensions at all.

---

## Latent Space Quality

The t-SNE plot shows 10 cleanly separated clusters — one per digit. What
I found interesting is that visually similar digits end up physically close:
3s and 8s cluster near each other, as do 4s and 9s. The model figured out
structural similarity without ever being told about it.

The dimension sliders are the most convincing proof the latent space is
well-formed. Dragging a single slider produces smooth, continuous changes
to the output — stroke gets thicker, the digit tilts, loops open or close.
That kind of smooth interpolation only happens when the latent space is
properly regularized and continuous.

---

## On Reconstruction Blurriness

The reconstructions are slightly softer than the originals. This is expected
with BCE loss — it penalizes the average error across pixels, which naturally
produces smooth, averaged-out outputs rather than sharp edges. It is not a
sign of model failure. GANs and diffusion models handle this better, but
they are also significantly harder to train.

For the purposes of understanding and exploring the latent space, the
reconstruction quality here is more than sufficient.