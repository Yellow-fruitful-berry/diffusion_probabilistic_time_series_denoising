import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim, T):
        super().__init__()
        self.T = T
        self.lin1 = nn.Linear(1, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, t):
        t = t.float().unsqueeze(-1) / self.T
        return F.relu(self.lin2(F.relu(self.lin1(t))))


class Denoiser(nn.Module):
    def __init__(self, channels=1, hidden=64, T=100):
        super().__init__()
        self.time_emb = TimeEmbedding(hidden, T)

        self.net = nn.Sequential(
            nn.Conv1d(channels + hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, channels, 3, padding=1),
        )

    def forward(self, x, t):
        B, _, L = x.shape
        t_emb = self.time_emb(t).unsqueeze(-1).repeat(1, 1, L)
        x = torch.cat([x, t_emb], dim=1)
        return self.net(x)
