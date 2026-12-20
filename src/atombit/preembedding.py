"""One equivariant geometry aggregation before the formal interaction blocks."""
import torch
from torch import nn
from .tensor_ops import scatter_add
from .parity import stf

class GeometricPreembedding(nn.Module):
    def __init__(self, width, num_rbf, seed, high_only=False):
        super().__init__()
        self.width = width
        self.high_only = high_only
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.amplitudes = nn.Sequential(nn.Linear(num_rbf+2*width, width), nn.SiLU(), nn.Linear(width, 3*width))
            self.mix = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(3)])

    def forward(self, embedding, raw_bessel, rhat, envelope, center, neighbor, degree):
        amplitudes = self.amplitudes(torch.cat((raw_bessel, embedding[center], embedding[neighbor]), -1)).reshape(-1, 3, self.width)
        amplitudes = amplitudes * envelope[:, None, None]
        angular = (rhat[:, :, None]*rhat[:, None, :]).unsqueeze(-1)
        edges = (amplitudes[:, 0], rhat[:, :, None]*amplitudes[:, 1, None, :], stf(angular)*amplitudes[:, 2, None, None, :])
        values = [None if self.high_only and l == 0 else self.mix[l](scatter_add(x, center, dim_size=len(embedding))*degree.reshape(len(embedding), *([1]*l), 1)) for l,x in enumerate(edges)]
        return (embedding if self.high_only else embedding+values[0]), values[1], values[2]
