"""First-layer bounded 1- density self-product into a 2+ STF increment."""
import torch
from torch import nn


class DensityProduct(nn.Module):
    channels = 8

    def __init__(self, width: int, seed: int):
        super().__init__()
        # CPU-only fork preserves the parent's CPU/CUDA RNG and shared weights.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projection = nn.Linear(width, self.channels, bias=False)
            self.output = nn.Linear(self.channels, width, bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self, rho):
        x = self.projection(rho)
        u = x * torch.rsqrt(1.0 + x.square().sum(dim=1, keepdim=True))
        outer = u.unsqueeze(2) * u.unsqueeze(1)
        trace = u.square().sum(dim=1)
        eye = torch.eye(3, dtype=u.dtype, device=u.device)[None, :, :, None]
        basis = outer - eye * trace[:, None, None, :] / 3.0
        return self.output(basis)
