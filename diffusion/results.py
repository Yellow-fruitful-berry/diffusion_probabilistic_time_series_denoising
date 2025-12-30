import torch
from matplotlib import pyplot as plt


def collect_samples(sampler, model, shape, diffusion, num_samples):
    samples = []
    for _ in range(num_samples):
        samples.append(sampler(model, shape, diffusion))
    return torch.stack(samples)


def plot_quantiles_subplot(samples_list, titles, clean):
    L = clean.shape[-1]
    num_plots = len(samples_list)

    fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots), sharex=True)
    if num_plots == 1:
        axes = [axes]

    for ax, samples, title in zip(axes, samples_list, titles):
        q10 = torch.quantile(samples, 0.10, dim=0)
        q90 = torch.quantile(samples, 0.90, dim=0)
        q50 = torch.quantile(samples, 0.50, dim=0)

        for s in samples:
            ax.plot(s, color="gray", alpha=0.2)

        ax.fill_between(range(L), q10, q90, alpha=0.3)
        ax.plot(q50, linewidth=2, label="Median")
        ax.plot(clean.squeeze(), color="black", linewidth=2, label="Ground truth")

        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.show()
