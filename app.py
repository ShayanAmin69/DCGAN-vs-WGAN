# app.py  —  Gradio Demo for DCGAN vs WGAN-GP
import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

# ── Architecture (must match training) ───────────────────────────
NZ, NGF, NC = 100, 64, 3

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(NZ, NGF*8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(NGF*8), nn.ReLU(True),
            nn.ConvTranspose2d(NGF*8, NGF*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF*4), nn.ReLU(True),
            nn.ConvTranspose2d(NGF*4, NGF*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF*2), nn.ReLU(True),
            nn.ConvTranspose2d(NGF*2, NGF,   4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF),   nn.ReLU(True),
            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, x): return self.main(x)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dcgan_G = Generator().to(DEVICE)
wgan_G  = Generator().to(DEVICE)

dcgan_G.load_state_dict(torch.load("dcgan_generator_final.pt", map_location=DEVICE))
wgan_G.load_state_dict(torch.load("wgan_generator_final.pt",  map_location=DEVICE))
dcgan_G.eval(); wgan_G.eval()

# ── Helpers ───────────────────────────────────────────────────────
def tensor_to_pil(t):
    img = (t.squeeze().permute(1,2,0).cpu().numpy() * 0.5 + 0.5)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(img)

def make_grid_pil(imgs, nrow=5):
    """Stitch PIL images into a grid."""
    w, h = imgs[0].size
    cols  = nrow
    rows  = (len(imgs) + cols - 1) // cols
    grid  = Image.new("RGB", (cols*w + (cols-1)*2, rows*h + (rows-1)*2), (30,30,30))
    for i, img in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(img, (c*(w+2), r*(h+2)))
    return grid

def generate(model, n, seed):
    torch.manual_seed(seed)
    z = torch.randn(n, NZ, 1, 1, device=DEVICE)
    with torch.no_grad():
        out = model(z)
    return [tensor_to_pil(out[i]) for i in range(n)]

# ── Gradio function ───────────────────────────────────────────────
def run(n_images: int, seed: int):
    n = int(n_images)
    dcgan_imgs = generate(dcgan_G, n, seed)
    wgan_imgs  = generate(wgan_G,  n, seed)
    return make_grid_pil(dcgan_imgs), make_grid_pil(wgan_imgs)

# ── UI ────────────────────────────────────────────────────────────
with gr.Blocks(title="GAN Comparison: DCGAN vs WGAN-GP", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎨 GAN Image Generator: DCGAN vs WGAN-GP
    Generate anime faces using both models and compare diversity & quality.
    """)

    with gr.Row():
        n_slider   = gr.Slider(1, 20, value=10, step=1, label="Number of Images")
        seed_input = gr.Number(value=42, label="Random Seed", precision=0)
    
    btn = gr.Button("⚡ Generate", variant="primary", scale=1)

    with gr.Row():
        dcgan_out = gr.Image(label="DCGAN Output",   type="pil")
        wgan_out  = gr.Image(label="WGAN-GP Output", type="pil")

    gr.Markdown("""
    ### 📊 Key Differences
    | Feature | DCGAN | WGAN-GP |
    |---|---|---|
    | Loss Function | Binary Cross-Entropy | Wasserstein Distance |
    | Output Layer | Sigmoid | None (raw score) |
    | Normalization | BatchNorm | InstanceNorm |
    | Critic Updates/Step | 1 | 5 |
    | Gradient Penalty | ❌ | ✅ (λ=10) |
    | Mode Collapse Risk | Higher | Much Lower |
    """)

    btn.click(run, inputs=[n_slider, seed_input], outputs=[dcgan_out, wgan_out])

demo.launch(share=True)