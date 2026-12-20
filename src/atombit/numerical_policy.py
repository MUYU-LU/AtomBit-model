"""Explicit m089 normalization arithmetic, with caller-owned affine parameters."""
import math
import torch
import torch.nn.functional as F

def layer_norm(x, shape, weight, bias, eps=1e-5, fp64=False):
    if not fp64:
        return F.layer_norm(x, shape, weight, bias, eps)
    return F.layer_norm(x.double(), shape, weight.double() if weight is not None else None,
                        bias.double() if bias is not None else None, eps).to(x.dtype)

def odd_scalar_norm(x, weight, eps=1e-6, fp64=False):
    y=x.double() if fp64 else x
    w=weight.double() if fp64 else weight
    return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+eps)*w).to(x.dtype)

def joint_norm(states, types, gamma, beta, eps, fp64=False, high_only=False):
    # Parameter objects remain owned by original modules; no aliases registered.
    work={t:x.double() if fp64 else x for t,x in states.items()}
    centered=dict(work)
    centered[0,1]=work[0,1]-work[0,1].mean(-1,keepdim=True)
    powers=[]
    for l,p in types:
        x=centered[l,p]
        powers.append(x.square() if l==0 else x.square().sum(tuple(range(1,l+1)))/(2*l+1))
    scale=torch.rsqrt(torch.stack(powers,dim=1).mean((1,2))+eps)
    out=dict(states)
    for t in types:
        if high_only and t not in [(1,-1),(2,1)]:continue
        w=gamma[t].double() if fp64 else gamma[t]
        y=centered[t]*scale.reshape(-1,*([1]*(t[0]+1)))*w
        if t==(0,1):y=y+(beta.double() if fp64 else beta)
        out[t]=y.to(states[t].dtype)
    return out

def bessel_from_squared_distance(q, k, prefactor):
    """Stable sin(k*r)/r kernel with differentiable q=r^2 input."""
    x2=k.square()*q
    small=x2<=1.0
    # Both evaluated branches stay finite, including their backward graphs.
    series_x2=torch.where(small,x2,torch.zeros_like(x2))
    polynomial=torch.full_like(series_x2,1/355687428096000) # 1/17!
    for n in range(7,-1,-1):
        polynomial=polynomial*series_x2+((-1)**n)/math.factorial(2*n+1)
    series=k*polynomial
    regular_q=torch.where(small,torch.ones_like(x2),q.expand_as(x2))
    r=torch.sqrt(regular_q)
    regular=torch.sin(k*r)/r
    return prefactor*torch.where(small,series,regular)
