"""Joint initial-state normalization with Cartesian irreducible metric."""
import torch
from torch import nn
from .parity import STATES,NATURAL,state_name

def statistics(states, mode):
    types=NATURAL if mode=='natural' else STATES
    centered=dict(states)
    centered[0,1]=states[0,1]-states[0,1].mean(-1,keepdim=True)
    powers=[]
    for l,p in types:
        x=centered[l,p]
        powers.append(x.square() if l==0 else x.square().sum(tuple(range(1,l+1)))/(2*l+1))
    S=torch.stack(powers,dim=1).mean((1,2))
    return centered,S,torch.rsqrt(S+1e-5)

class InitialJointNorm(nn.Module):
    def __init__(self,width,parity_mode,mode):
        super().__init__()
        self.parity_mode=parity_mode;self.mode=mode
        self.types=NATURAL if parity_mode=='natural' else STATES
        self.gamma=nn.ParameterDict({state_name(t):nn.Parameter(torch.ones(width)) for t in self.types})
        self.beta=nn.Parameter(torch.zeros(width))
    def forward(self,states):
        if getattr(self,'policy_fp64',False):
            from .numerical_policy import joint_norm
            return joint_norm(states,self.types,{t:self.gamma[state_name(t)] for t in self.types},self.beta,1e-5,True,self.mode=='high')
        centered,S,scale=statistics(states,self.parity_mode)
        out=dict(states)
        for t in self.types:
            l,p=t
            if self.mode=='high' and t not in [(1,-1),(2,1)]:continue
            out[t]=centered[t]*scale.reshape(-1,*([1]*(l+1)))*self.gamma[state_name(t)]
            if t==(0,1):out[t]=out[t]+self.beta
        return out
