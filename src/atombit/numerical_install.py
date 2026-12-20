"""Install explicit feature-Norm policy without new parameters or RNG draws."""
import torch
from torch import nn
from .numerical_policy import layer_norm
class PolicyLayerNorm(nn.LayerNorm):
    def forward(self,x):
        return layer_norm(x,self.normalized_shape,self.weight,self.bias,self.eps,True)
def install(model,cfg):
    whitelist={'embedding_norm':model.embedding_norm,'geom_basis.rbf_mlp.1':model.geom_basis.rbf_mlp[1]}
    for i,block in enumerate(model.blocks):
        block.joint_input=cfg.block_joint_norm and (not cfg.block_joint_norm_second_only or i == 1)
        block.norm_fp64=cfg.norm_fp64
        block.feature_eps=1e-5 if cfg.norm_unified_eps else 1e-6
        whitelist[f'blocks.{i}.norm']=block.norm
        if hasattr(block,'scalar_update_mlp'):
            whitelist[f'blocks.{i}.scalar_update_mlp.1']=block.scalar_update_mlp[1]
        for name,norm in block.sector_norms.items():
            norm.policy_fp64=cfg.norm_fp64;norm.policy_eps=block.feature_eps
            whitelist[f'blocks.{i}.sector_norms.{name}']=norm
    if hasattr(model,'initial_joint_norm'):
        model.initial_joint_norm.policy_fp64=cfg.norm_fp64
        whitelist['initial_joint_norm']=model.initial_joint_norm
    if cfg.norm_fp64:
        for module in whitelist.values():
            if isinstance(module,nn.LayerNorm):module.__class__=PolicyLayerNorm
    model.numerical_norm_whitelist=tuple(whitelist)
