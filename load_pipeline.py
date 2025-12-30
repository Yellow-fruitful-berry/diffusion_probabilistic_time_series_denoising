import pandas as pd
import torch
import torch.nn.functional as F

from diffusion.schedules import cosine_beta_schedule, make_diffusion_constants
from diffusion.models import Denoiser
from diffusion.sampling import q_sample, sample_ddpm, sample_ddim, sample_deterministic
from diffusion.results import collect_samples, plot_quantiles_subplot
from diffusion.metrics import crps_mc, quantile_score


clean = pd.read_csv("data/L1-train.csv")["w1"].values[:24]
clean = torch.tensor(clean, dtype=torch.float32).view(1, 1, -1)

mean, std = clean.mean(), clean.std()
clean = (clean - mean) / std

T = 100
betas = cosine_beta_schedule(T)
diffusion = make_diffusion_constants(betas)

model = Denoiser(T=T)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


num_samples = 50
samples_ddpm = collect_samples(sample_ddpm, model, clean.shape, diffusion, num_samples)
samples_ddim = collect_samples(sample_ddim, model, clean.shape, diffusion, num_samples)
samples_det = collect_samples(sample_deterministic, model, clean.shape, diffusion, num_samples)

plot_quantiles_subplot(
    [samples_ddpm, samples_ddim, samples_det],
    ["DDPM", "DDIM", "Deterministic"],
    clean,
)

for name, samples in {
    "DDPM": samples_ddpm,
    "DDIM": samples_ddim,
    "Deterministic": samples_det,
}.items():
    print(f"\n{name}")
    print("CRPS:", crps_mc(samples, clean))
    print("Q10:", quantile_score(samples, clean, 0.10))
    print("Q90:", quantile_score(samples, clean, 0.90))
