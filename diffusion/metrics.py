import torch


@torch.no_grad()
def sample_with_trajectory(model, shape, diffusion):
    betas = diffusion["betas"]
    alphas = diffusion["alphas"]
    alphas_bar = diffusion["alphas_bar"]
    T = diffusion["T"]

    x = torch.randn(shape)
    trajectory = [x.squeeze().cpu()]

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t)
        eps = model(x, t_batch)

        mean = (x - betas[t] / torch.sqrt(1 - alphas_bar[t]) * eps) / torch.sqrt(alphas[t])
        noise = torch.randn_like(x) if t > 0 else 0
        x = mean + torch.sqrt(betas[t]) * noise
        trajectory.append(x.squeeze().cpu())

    return trajectory


def crps_mc(samples, y):
    y = y.squeeze()
    term1 = torch.mean(torch.abs(samples - y), dim=0)
    term2 = torch.mean(
        torch.abs(samples[:, None, :] - samples[None, :, :]),
        dim=(0, 1),
    )
    return torch.mean(term1 - 0.5 * term2).item()


def quantile_score(samples, y, q):
    y = y.squeeze()
    qhat = torch.quantile(samples, q, dim=0)
    return torch.mean(torch.maximum(q * (y - qhat), (q - 1) * (y - qhat))).item()
