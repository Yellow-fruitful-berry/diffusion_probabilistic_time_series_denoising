import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-4, 0.02)

T = 100
betas = cosine_beta_schedule(T)
alphas = 1. - betas
alphas_bar = torch.cumprod(alphas, dim=0)

sqrt_ab = torch.sqrt(alphas_bar)
sqrt_1mab = torch.sqrt(1 - alphas_bar)


clean = pd.read_csv('data/L1-train.csv')['w1'].values[:24]

L = clean.shape[0]
t = torch.arange(L, dtype=torch.float32)
t = t / t.max()

clean = torch.from_numpy(clean.astype(np.float32)).unsqueeze(0).unsqueeze(0)

mean = torch.mean(clean)
std = torch.std(clean)
clean = (clean - mean) / std

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin1 = nn.Linear(1, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, t):
        t = t.float().unsqueeze(-1) / T
        return F.relu(self.lin2(F.relu(self.lin1(t))))

class Denoiser(nn.Module):
    def __init__(self, channels=1, hidden=64):
        super().__init__()
        self.time_emb = TimeEmbedding(hidden)

        self.net = nn.Sequential(
            nn.Conv1d(channels + hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, channels, 3, padding=1)
        )

    def forward(self, x, t):
        B, C, L = x.shape
        t_emb = self.time_emb(t).unsqueeze(-1).repeat(1, 1, L)
        x = torch.cat([x, t_emb], dim=1)
        return self.net(x)

def q_sample(x0, t, noise):
    return (
        sqrt_ab[t].view(-1, 1, 1) * x0 +
        sqrt_1mab[t].view(-1, 1, 1) * noise
    )

model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train_step(x0):
    B = x0.size(0)
    t = torch.randint(0, T, (B,))
    noise = torch.randn_like(x0)
    xt = q_sample(x0, t, noise)
    noise_pred = model(xt, t)
    loss = F.mse_loss(noise_pred, noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def sample_with_trajectory(model, shape):
    x = torch.randn(shape)
    trajectory = [x.squeeze().cpu()]

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        alpha = alphas[t]
        alpha_bar = alphas_bar[t]
        beta = betas[t]

        mean = (x - beta / torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha)
        noise = torch.randn_like(x) if t > 0 else 0
        x = mean + torch.sqrt(beta) * noise

        trajectory.append(x.squeeze().cpu())

    return trajectory


def crps_mc(samples, y):
    y = y.squeeze()
    term1 = torch.mean(torch.abs(samples - y), dim=0)
    term2 = torch.mean(torch.abs(samples[:,None,:] - samples[None,:,:]), dim=(0,1))
    return torch.mean(term1 - 0.5 * term2).item()

def quantile_score(samples, y, q):
    y = y.squeeze()
    qhat = torch.quantile(samples, q, dim=0)
    return torch.mean(torch.maximum(q*(y-qhat), (q-1)*(y-qhat))).item()


@torch.no_grad()
def sample_ddpm(model, shape):
    x = torch.randn(shape)
    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        mean = (x - betas[t] / torch.sqrt(1 - alphas_bar[t]) * eps) / torch.sqrt(alphas[t])
        noise = torch.randn_like(x) if t > 0 else 0
        x = mean + torch.sqrt(betas[t]) * noise
    return x.squeeze()

def sample_ddim(model, shape, eta=0.5):
    x = torch.randn(shape)
    for t in reversed(range(1, T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        x0_hat = (x - torch.sqrt(1 - alphas_bar[t]) * eps) / torch.sqrt(alphas_bar[t])

        noise = torch.randn_like(x) if eta > 0 else 0
        x = torch.sqrt(alphas_bar[t-1]) * x0_hat + torch.sqrt(1 - alphas_bar[t-1]) * eps + eta * noise

    return x.squeeze()

def sample_deterministic(model, shape):
    return sample_ddim(model, shape, eta=0.0)

num_samples = 50

def collect_samples(sampler):
    out = []
    for _ in range(num_samples):
        out.append(sampler(model, clean.shape))
    return torch.stack(out)

samples_ddpm = collect_samples(sample_ddpm)
samples_ddim = collect_samples(sample_ddim)
samples_det  = collect_samples(sample_deterministic)

def plot_quantiles(samples, title):
    q10 = torch.quantile(samples, 0.10, dim=0)
    q90 = torch.quantile(samples, 0.90, dim=0)
    q50 = torch.quantile(samples, 0.50, dim=0)

    plt.figure(figsize=(10,4))
    for s in samples:
        plt.plot(s, color="gray", alpha=0.2)

    plt.fill_between(range(L), q10, q90, alpha=0.3)
    plt.plot(q50, linewidth=2, label="Median")
    plt.plot(clean.squeeze(), color="black", linewidth=2, label="Ground truth")

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_quantiles_subplot(samples_list, titles, clean):

    num_plots = len(samples_list)
    fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4*num_plots), sharex=True)

    if num_plots == 1:
        axes = [axes]

    for ax, samples, title in zip(axes, samples_list, titles):
        q10 = torch.quantile(samples, 0.10, dim=0)
        q90 = torch.quantile(samples, 0.90, dim=0)
        q50 = torch.quantile(samples, 0.50, dim=0)

        for s in samples:
            ax.plot(s, color="gray", alpha=0.2)

        ax.fill_between(range(L), q10, q90, color="blue", alpha=0.3)
        ax.plot(q50, color="blue", linewidth=2, label="Median")

        ax.plot(clean.squeeze(), color="black", linewidth=2, label="Ground truth")

        ax.set_title(title)
        ax.legend()

    axes[-1].set_xlabel("Time (hours)")
    axes[-1].set_ylabel("Value")
    plt.tight_layout()
    plt.show()

plot_quantiles_subplot(
    [samples_ddpm, samples_ddim, samples_det],
    ["DDPM (Markovian)", "DDIM (Non-Markovian)", "Deterministic diffusion"],
    clean
)

for name, samples in {
    "DDPM": samples_ddpm,
    "DDIM": samples_ddim,
    "Deterministic": samples_det
}.items():
    print(f"\n{name}")
    print("CRPS:", crps_mc(samples, clean))
    print("Q10:", quantile_score(samples, clean, 0.10))
    print("Q90:", quantile_score(samples, clean, 0.90))
