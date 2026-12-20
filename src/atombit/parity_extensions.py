"""Optional m059 parity extensions, constructed after the original model reset."""
from torch import nn


class CenterDensityCross(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        # Identical construction order for terminal/joint and natural/full.
        self.h1 = nn.Linear(width, width, bias=False)
        self.rho1 = nn.Linear(width, width, bias=False)
        self.h2 = nn.Linear(width, width, bias=False)
        self.rho2 = nn.Linear(width, width, bias=False)
        if mode == 'terminal-cross':
            self.output = nn.Sequential(nn.Linear(2*width, 3*width, bias=False),
                                        nn.SiLU(), nn.Linear(3*width, 1, bias=False))
            nn.init.zeros_(self.output[-1].weight)
        elif mode == 'density-joint':
            self.output = nn.Linear(2*width, 3*width, bias=False)
            nn.init.zeros_(self.output.weight)
        else:
            raise ValueError('unknown center-density extension')

    def forward(self, normalized, densities):
        import torch
        vector = (self.h1(normalized[1,-1])*self.rho1(densities[1,-1])).sum(1)
        tensor = (self.h2(normalized[2,1])*self.rho2(densities[2,1])).sum((1,2))
        return self.output(torch.cat([vector,tensor],dim=-1))


class PathRadial(nn.Module):
    def __init__(self, num_rbf, width, routes):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(num_rbf,width),nn.SiLU(),nn.Linear(width,routes))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, raw_bessel):
        return 1 + self.network(raw_bessel)


class SeparatedPathChannel(nn.Module):
    """Scalar route/channel modulation; zero A preserves initial unit weights."""
    def __init__(self, num_rbf, width, routes, rank):
        super().__init__()
        import torch
        self.phi = nn.Sequential(nn.Linear(num_rbf, width), nn.SiLU(), nn.Linear(width, rank))
        self.A = nn.Parameter(torch.zeros(routes, width, rank))

    def forward(self, raw_bessel):
        import torch
        return 1 + torch.einsum('ek,pck->epc', self.phi(raw_bessel), self.A)


class PathGroupReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(6)])
        self.head = nn.Sequential(nn.Linear(6*width,3*width,bias=False),nn.SiLU(),nn.Linear(3*width,1,bias=False))
        nn.init.zeros_(self.head[-1].weight)

    def features(self, groups):
        import torch
        terms=[]
        for j,l in enumerate([1,2]):
            values=[self.projections[j*3+a](groups[l,a]) for a in range(3)]
            for a,b in [(0,1),(0,2),(1,2)]:
                terms.append((values[a]*values[b]).sum(tuple(range(1,l+1))))
        return torch.cat(terms,dim=-1)

    def forward(self, groups):
        return self.head(self.features(groups))


class NeighborMomentReadout(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.Av=nn.Linear(width,width,bias=False)
        self.AT=nn.Linear(width,width,bias=False)
        self.BQ=nn.Linear(width,width,bias=False)
        self.head=nn.Sequential(nn.Linear(2*width,3*width,bias=False),nn.SiLU(),nn.Linear(3*width,1,bias=False))
        nn.init.zeros_(self.head[-1].weight)

    def moments(self,u,center,degree_factor,n):
        from .tensor_ops import scatter_add
        from .parity import stf
        v=self.Av(u)
        S=scatter_add(v.square().sum(1),center,dim_size=n)*degree_factor.square().reshape(n,1)
        T=scatter_add(stf(v.unsqueeze(2)*v.unsqueeze(1)),center,dim_size=n)*degree_factor.square().reshape(n,1,1,1)
        return S,T

    def features(self,u,center,degree_factor,rho2):
        import torch
        S,T=self.moments(u,center,degree_factor,len(rho2))
        C=(self.AT(T)*self.BQ(rho2)).sum((1,2))
        return torch.cat([S,C],dim=-1)

    def forward(self,u,center,degree_factor,rho2):
        return self.head(self.features(u,center,degree_factor,rho2))


EDGE_TENSOR_ROUTES = ((0,1,2,2,1,'prod'), (2,1,0,2,1,'prod'), (1,-1,1,2,1,'outer'), (2,1,2,2,1,'mat_mul_sym'))

class EdgeTensorCross(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.projections=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(4)])
        self.U=nn.Linear(6*width,width,bias=False)
        nn.init.zeros_(self.U.weight)

    def features(self,paths):
        import torch
        values=[p(x) for p,x in zip(self.projections,paths)]
        return torch.cat([(values[a]*values[b]).sum((1,2)) for a in range(4) for b in range(a+1,4)],dim=-1)

    def forward(self,paths):
        return self.U(self.features(paths))


def install_factorial(blocks, config):
    """Orthogonal factors with exact historical initialization streams.

    Channel radial and replacement gates use m060's interleaved stream.
    Off/path also consume that same stream for gates, discarding radial modules.
    Path uses its original m059 stream; C uses a separate m059 stream.
    All forks restore the caller CPU RNG and never seed the CUDA generator.
    """
    import torch
    from .parity import ROUTES
    width = config.hidden_dim
    if config.parity_factorial_radial == 'path-channel' or not config.parity_factorial_gate_distance:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parity_extension_seed)
            for block in blocks:
                radial = SeparatedPathChannel(config.num_rbf, width, len(ROUTES), config.parity_extension_rank)
                gate = nn.Sequential(nn.Linear(2*width, width, bias=False), nn.SiLU(), nn.Linear(width, 6*width, bias=False))
                nn.init.zeros_(gate[-1].weight)
                if config.parity_factorial_radial == 'path-channel':
                    block.path_radial = radial
                if not config.parity_factorial_gate_distance:
                    block.phys_bias_mlp = gate
                    block.separated_environment_gate = True
    if config.parity_factorial_radial == 'path':
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parity_extension_seed)
            for block in blocks:
                block.path_radial = PathRadial(config.num_rbf, width, len(ROUTES))
    if config.parity_factorial_terminal_cross:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parity_extension_seed)
            blocks[1].center_density_cross = CenterDensityCross(width, 'terminal-cross')
