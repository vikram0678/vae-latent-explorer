# VAE Latent Space Analysis

## Training Summary

The VAE was trained for 30 epochs on MNIST (60,000 training / 10,000 test images) with a 16-dimensional latent space and KL annealing over the first 10 epochs.

### KL Annealing Effect

Starting with β=0 prevents posterior collapse by allowing the model to first learn useful reconstructions without the KL term forcing all posteriors to the prior. As β ramps to 1.0, the model is gradually pushed to use the latent space efficiently — compressing information into a structured, continuous distribution rather than memorizing.

Without annealing, the KL term can dominate early training, causing the encoder to output near-zero μ and logvar for all inputs (posterior collapse), leaving the decoder to function as a standard deterministic autoencoder with no useful latent structure.

## Latent Space Structure

The t-SNE projection shows clear, well-separated clusters for each digit class, demonstrating that the VAE has learned a meaningful latent representation. Digit classes that are visually similar (e.g., 4 and 9, 3 and 8) appear closer together in latent space.

## Active Dimensions

Approximately 10–12 out of 16 dimensions have KL > 0.1, meaning the model actively uses these dimensions to encode information. The remaining 3–6 dimensions are "dead" — their posteriors match the prior exactly, contributing no information.

This is expected behavior: 16 dimensions is more than necessary for MNIST, so the model selectively uses only the dimensions it needs.

## Reconstruction Quality

Reconstructions preserve digit class, style, and stroke thickness with high fidelity. The main loss of detail is in fine texture, which is expected from BCE reconstruction loss (which tends to produce slightly blurry outputs).

## Latent Interpolation

Moving individual latent dimensions produces smooth, interpretable changes:
- Some dimensions control stroke thickness
- Some control digit tilt/rotation
- Some control style variations within a class (e.g., open vs. closed loops in digit 4)

This demonstrates that the latent space is continuous and partially disentangled — a hallmark of a well-trained VAE.
