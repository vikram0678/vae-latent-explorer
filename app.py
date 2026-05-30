"""
app.py — VAE Latent Space Explorer (Streamlit)

Features:
  1. Latent Space Map   — t-SNE / PCA scatter coloured by digit class
  2. Dimension Sliders  — move sliders → watch digit morph in real-time
  3. Reconstruction Viewer — original vs reconstruction side-by-side
  4. KL per Dimension Chart — which latent dims are actually used
"""

import numpy as np
import streamlit as st
import torch
from torchvision import datasets, transforms
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from model import VAE

# Config 
LATENT_DIM  = 16
MODEL_PATH  = "models/vae.pt"
DEVICE      = torch.device("cpu")
N_SAMPLES   = 2000   # samples used for latent space map

st.set_page_config(page_title="VAE Latent Explorer", layout="wide", page_icon="🔬")

# Load model 
@st.cache_resource
def load_model():
    vae = VAE(LATENT_DIM).to(DEVICE)
    vae.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    vae.eval()
    return vae

# Load MNIST subset 
@st.cache_data
def load_data(n=N_SAMPLES):
    ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    imgs  = ds.data[:n].float() / 255.0          # (n, 28, 28)
    labels = ds.targets[:n].numpy()
    return imgs, labels

# Encode dataset 
@st.cache_data
def encode_dataset(_model, _imgs):
    x = _imgs.unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        mu, logvar = _model.encoder(x)

    return mu.cpu().numpy(), logvar.cpu().numpy()

vae    = load_model()
imgs, labels = load_data()
mus, logvars = encode_dataset(vae, imgs)

 
# Sidebar
 
st.sidebar.title("🔬 VAE Latent Explorer")
st.sidebar.markdown("Trained on **MNIST** with KL annealing (β warm-up over 10 epochs).")
tab = st.sidebar.radio(
    "Navigate",
    ["🗺️ Latent Space Map", "🎛️ Dimension Sliders", "🖼️ Reconstruction Viewer", "📊 KL per Dimension"],
)

 
# 1 Latent Space Map
 
if tab == "🗺️ Latent Space Map":
    st.header("🗺️ Latent Space Map")
    st.markdown("Projects the **μ** vectors from the encoder into 2-D using t-SNE or PCA.")

    col1, col2 = st.columns([1, 3])
    method = col1.radio("Projection", ["t-SNE", "PCA"])
    digit_filter = col2.multiselect(
        "Show digits", list(range(10)), default=list(range(10))
    )

    mask   = np.isin(labels, digit_filter)
    z_plot = mus[mask]
    l_plot = labels[mask]

    with st.spinner(f"Running {method}…"):
        if method == "t-SNE":
            proj = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(z_plot)
        else:
            proj = PCA(n_components=2, random_state=42).fit_transform(z_plot)

    fig = px.scatter(
        x=proj[:, 0], y=proj[:, 1],
        color=l_plot.astype(str),
        labels={"x": "Dim 1", "y": "Dim 2", "color": "Digit"},
        title=f"{method} of Latent Space (μ vectors)",
        color_discrete_sequence=px.colors.qualitative.Plotly,
        opacity=0.7,
        width=800, height=550,
    )
    fig.update_traces(marker_size=4)
    st.plotly_chart(fig, use_container_width=True)

 
# 2 Dimension Sliders
 
elif tab == "🎛️ Dimension Sliders":
    st.header("🎛️ Dimension Sliders")
    st.markdown(
        "Start from a **digit's mean latent code**, then slide individual dimensions "
        "to watch the reconstruction morph."
    )

    seed_digit = st.selectbox("Seed digit", list(range(10)), index=0)

    # mean μ for the chosen digit
    idx  = np.where(labels == seed_digit)[0]
    z_seed = mus[idx].mean(axis=0).copy()

    st.markdown("#### Adjust latent dimensions")
    cols = st.columns(4)
    z_edit = z_seed.copy()
    for i in range(LATENT_DIM):
        col = cols[i % 4]
        z_edit[i] = col.slider(
            f"z[{i}]", -3.0, 3.0, float(z_seed[i]), step=0.05, key=f"slider_{i}"
        )

    z_tensor = torch.tensor(z_edit, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        recon = vae.decode(z_tensor).squeeze().numpy()

    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(recon, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title("Generated image", fontsize=10)
    st.pyplot(fig, use_container_width=False)

 
# 3 Reconstruction Viewer
elif tab == "🖼️ Reconstruction Viewer":
    st.header("🖼️ Reconstruction Viewer")
    st.markdown("Pick a test image and compare **original** vs **reconstruction**.")

    digit_choice = st.selectbox("Choose digit class", list(range(10)))
    idx_pool = np.where(labels == digit_choice)[0]
    sample_i = st.slider("Sample index", 0, len(idx_pool) - 1, 0)
    idx = idx_pool[sample_i]

    x_orig = imgs[idx].unsqueeze(0).unsqueeze(0).to(DEVICE)   # (1,1,28,28)
    with torch.no_grad():
        x_recon, mu, logvar = vae(x_orig)

    orig  = imgs[idx].numpy()
    recon = x_recon.squeeze().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(3, 1))
    axes[0].imshow(orig,  cmap="gray"); axes[0].set_title("Original");      axes[0].axis("off")
    axes[1].imshow(recon, cmap="gray"); axes[1].set_title("Reconstruction"); axes[1].axis("off")
    st.pyplot(fig)

    mu_np = mu.squeeze().numpy()
    st.markdown("**Latent μ vector**")
    fig2 = go.Figure(go.Bar(x=[f"z{i}" for i in range(LATENT_DIM)], y=mu_np))
    fig2.update_layout(height=250, margin=dict(t=20, b=20), yaxis_title="μ value")
    st.plotly_chart(fig2, use_container_width=True)

# 4 KL per Dimension
elif tab == "📊 KL per Dimension":
    st.header("📊 KL per Dimension")
    st.markdown(
        "Average KL divergence **per latent dimension** across the test set. "
        "Dimensions near 0 are 'dead' (ignored by the model)."
    )

    # KL_i = -0.5 * (1 + logvar_i - mu_i^2 - exp(logvar_i))
    kl_per_dim = -0.5 * (1 + logvars - mus**2 - np.exp(logvars))
    kl_mean    = kl_per_dim.mean(axis=0)   # (latent_dim,)

    order = np.argsort(kl_mean)[::-1]
    labels_dim = [f"z{i}" for i in order]
    values_dim = kl_mean[order]

    fig = go.Figure(go.Bar(
        x=labels_dim, y=values_dim,
        marker_color=["steelblue" if v > 0.1 else "lightgray" for v in values_dim],
    ))
    fig.update_layout(
        height=400,
        xaxis_title="Latent Dimension",
        yaxis_title="Mean KL Divergence",
        title="Active vs Dead Latent Dimensions",
    )
    st.plotly_chart(fig, use_container_width=True)

    active = int((kl_mean > 0.1).sum())
    st.metric("Active dimensions (KL > 0.1)", f"{active} / {LATENT_DIM}")
    st.metric("Total KL (nats)", f"{kl_mean.sum():.2f}")
