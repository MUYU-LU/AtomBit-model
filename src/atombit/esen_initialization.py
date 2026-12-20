"""eSEN radial initialization with global Cartesian axial harmonics.

Reference radial recipe: FAIRchem 977a80328f2be44649b414a9907a1d6ef2f81e95.
No local frames, Wigner matrices or e3nn calls. See m080-global-derivation.md.
"""
import math
import torch
from torch import nn

class ESENNodeInitialization(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from .vendor.esen.nn.radial import GaussianSmearing, EnvelopedBesselBasis, RadialMLP, PolynomialEnvelope
        h=cfg.hidden_dim;edge=cfg.esen_edge_channels
        self.radial_kind=cfg.esen_distance_function
        self.width=h;self.cutoff=cfg.cutoff;self.use_envelope=cfg.esen_use_envelope
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.esen_initialization_seed)
            self.sphere_embedding=nn.Embedding(cfg.esen_max_num_elements,h)
            self.distance_expansion=None if self.radial_kind=='host_bessel' else (GaussianSmearing(0.,cfg.cutoff,cfg.esen_num_distance_basis,2.) if cfg.esen_distance_function=='gaussian' else EnvelopedBesselBasis(cfg.esen_num_distance_basis,cfg.cutoff))
            self.source_embedding=nn.Embedding(cfg.esen_max_num_elements,edge)
            self.target_embedding=nn.Embedding(cfg.esen_max_num_elements,edge)
            nn.init.uniform_(self.source_embedding.weight.data,-.001,.001)
            nn.init.uniform_(self.target_embedding.weight.data,-.001,.001)
            # Keep the reference radial parameter key path.
            self.edge_degree_embedding=nn.Module()
            self.edge_degree_embedding.rad_func=RadialMLP([cfg.esen_num_distance_basis+2*edge,edge,edge,3*h])
            if self.use_envelope and self.radial_kind!='host_bessel':self.edge_degree_embedding.envelope=PolynomialEnvelope(exponent=5)

    def forward(self,z,center,neighbor,host_vector,host_raw_bessel=None,host_envelope=None):
        vec=-host_vector
        distance=torch.linalg.vector_norm(vec,dim=-1)
        if not bool(torch.isfinite(vec).all()) or not bool(torch.isfinite(distance).all()) or bool((distance==0).any()):raise ValueError('eSEN initialization requires finite nonzero edge vectors')
        # Nonzero edge distance is required; no epsilon or clipped frame.
        n=vec/distance[:,None]
        if self.radial_kind=='host_bessel':
            if host_raw_bessel is None or host_envelope is None:raise ValueError('host radial tensors required')
            radial=host_raw_bessel
        else:radial=self.distance_expansion(distance)
        features=torch.cat((radial,self.source_embedding(z[neighbor]),self.target_embedding(z[center])),dim=1)
        a=self.edge_degree_embedding.rad_func(features).reshape(-1,3,self.width)
        if self.radial_kind=='host_bessel':a=a*host_envelope[:,None,None]
        elif self.use_envelope:a=a*self.edge_degree_embedding.envelope(distance/self.cutoff)[:,None,None]
        eye=torch.eye(3,dtype=n.dtype,device=n.device)
        g2=math.sqrt(1.5)*(n[:,:,None]*n[:,None,:]-eye[None]/3)
        u=(a[:,0],n[:,:,None]*a[:,1,None,:],g2[:,:,:,None]*a[:,2,None,None,:])
        values=[]
        for l,v in enumerate(u):
            x=v.new_zeros((len(z),*([3]*l),self.width))
            x.index_add_(0,center,v/5.)
            values.append(x)
        return self.sphere_embedding(z)+values[0],values[1],values[2]
