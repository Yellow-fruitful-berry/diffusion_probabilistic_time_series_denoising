import torch


def q_sample(x0, t, noise, sqrt_ab, sqrt_1mab):
    return (
        sqrt_ab[t].view(-1, 1, 1) * x0
        + sqrt_1mab[t].view(-1, 1, 1) * noise
    )


@torch.no_grad()
def sample_ddpm(model, shape, diffusion):
    betas = diffusion["betas"]
    alphas = diffusion["alphas"]
    alphas_bar = diffusion["alphas_bar"]
    T = diffusion["T"]

    x = torch.randn(shape)
    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        mean = (x - betas[t] / torch.sqrt(1 - alphas_bar[t]) * eps) / torch.sqrt(alphas[t])
        noise = torch.randn_like(x) if t > 0 else 0
        x = mean + torch.sqrt(betas[t]) * noise

    return x.squeeze()


@torch.no_grad()
def sample_ddim(model, shape, diffusion, eta=0.5):
    alphas_bar = diffusion["alphas_bar"]
    T = diffusion["T"]

    x = torch.randn(shape)
    for t in reversed(range(1, T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        x0_hat = (x - torch.sqrt(1 - alphas_bar[t]) * eps) / torch.sqrt(alphas_bar[t])

        noise = torch.randn_like(x) if eta > 0 else 0
        x = (
            torch.sqrt(alphas_bar[t - 1]) * x0_hat
            + torch.sqrt(1 - alphas_bar[t - 1]) * eps
            + eta * noise
        )

    return x.squeeze()


def sample_deterministic(model, shape, diffusion):
    return sample_ddim(model, shape, diffusion, eta=0.0)
