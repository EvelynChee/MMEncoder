from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmaction.apis import init_recognizer
from mmaction.models.backbones.vit_mae import Block, Attention
from mmcv.cnn.bricks.transformer import FFN, PatchEmbed
from .adapter import Adapter, Gating

class Block(Block):
    """The basic block in the Vision Transformer.

    Args:
        embed_dims (int): Dimensions of embedding.
        num_heads (int): Number of parallel attention heads.
        mlp_ratio (int): The ratio between the hidden layer and the
            input layer in the FFN. Defaults to 4.
        qkv_bias (bool): If True, add a learnable bias to q and v.
            Defaults to True.
        qk_scale (float): Override default qk scale of
            ``head_dim ** -0.5`` if set. Defaults to None.
        drop_rate (float): Dropout ratio of output. Defaults to 0.
        attn_drop_rate (float): Dropout ratio of attention weight.
            Defaults to 0.
        drop_path_rate (float): Dropout ratio of the residual branch.
            Defaults to 0.
        init_values (float): Value to init the multiplier of the
            residual branch. Defaults to 0.
        act_cfg (dict or ConfigDict): Config for activation layer in FFN.
            Defaults to `dict(type='GELU')`.
        norm_cfg (dict or ConfigDict): Config for norm layers.
            Defaults to `dict(type='LN', eps=1e-6)`.
        init_cfg (dict or ConfigDict, optional): The Config
            for initialization. Defaults to None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 init_values=0.0,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN', eps=1e-6),
                 init_cfg=None,
                 adapter=False,
                 n_experts=1,
                 **kwargs) -> None:
        super().__init__(
             embed_dims,
             num_heads,
             mlp_ratio,
             qkv_bias,
             qk_scale,
             drop_rate,
             attn_drop_rate,
             drop_path_rate,
             init_values,
             act_cfg,
             norm_cfg,
             init_cfg,
             **kwargs
        )

        self.adaptmlp = None
        self.adapter_list = None
        self.router = None
        self.n_experts = n_experts
        if adapter:
            if n_experts > 1:
                self.router = Gating(embed_dims, n_experts, top_k=2)

                self.adapter_list = nn.ModuleList()
                for _ in range(n_experts):
                    self.adapter_list.append(
                        Adapter(
                            d_model=embed_dims,
                            dropout=0.1, bottleneck=64,
                            init_option='lora',
                            adapter_scalar=0.1,
                            adapter_layernorm_option='none',
                        )
                    )
                self.choosen_count = torch.zeros([n_experts])       
                self.record_count = False
                self.testing = False
                
            else:
                self.adaptmlp = Adapter(
                    d_model=embed_dims, dropout=0.1, bottleneck=64,
                    init_option='lora',
                    adapter_scalar=0.1,
                    adapter_layernorm_option='none',
                )
                
    def reset_counter(self):
        self.choosen_count[:] = 0
    
    def forward(self, x):
        """Defines the computation performed at every call.

        Args:
            x (Tensor): The input data with size of (B, N, C).
        Returns:
            Tensor: The output of the transformer block, same size as inputs.
        """
        if hasattr(self, 'gamma_1'):
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            if self.adaptmlp is not None:
                y = self.adaptmlp(x, add_residual=False)
            elif self.adapter_list is not None:
                part_sizes, gates, batch_index, nonzero_gates = self.router(
                    [x], train=(not self.testing) and (not self.record_count)
                ) 
                if self.record_count:
                    nonzero_indices = torch.nonzero(gates)
                    counter = Counter(nonzero_indices[:, 1].tolist())
                    for number, count in counter.items():
                        self.choosen_count[number] = self.choosen_count[number] + count

                x_exp = self.router.dispatch([x], batch_index, part_sizes)[0]
                
                exp_out = []
                for j in range(self.n_experts):
                    if part_sizes[j] > 0:
                        exp_out.append(self.adapter_list[j](x_exp[j], add_residual=False))

                y = self.router.combine(
                    [exp_out], gates, batch_index, nonzero_gates
                )[0]
            
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
            if self.adaptmlp is not None or self.adapter_list is not None:
                x = x + y
        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            if self.adaptmlp is not None:
                y = self.adaptmlp(x, add_residual=False)
            elif self.adapter_list is not None:
                part_sizes, gates, batch_index, nonzero_gates = self.router(
                    [x], train=(not self.testing) and (not self.record_count)
                ) 
                if self.record_count:
                    nonzero_indices = torch.nonzero(gates)
                    counter = Counter(nonzero_indices[:, 1].tolist())
                    for number, count in counter.items():
                        self.choosen_count[number] = self.choosen_count[number] + count

                x_exp = self.router.dispatch([x], batch_index, part_sizes)[0]
                
                exp_out = []
                for j in range(self.n_experts):
                    if part_sizes[j] > 0:
                        exp_out.append(self.adapter_list[j](x_exp[j], add_residual=False))

                y = self.router.combine(
                    [exp_out], gates, batch_index, nonzero_gates
                )[0]
            
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            if self.adaptmlp is not None or self.adapter_list is not None:
                x = x + y
        return x



# +
class VideoMAE(nn.Module):

    def __init__(
        self,
        adapter=False,
        n_experts=1,
        **kwargs
    ):
        super(VideoMAE, self).__init__()

        config_file = 'pretrained/configs/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py'
        checkpoint_file = 'pretrained/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-860a3cd3.pth'
        self.model = init_recognizer(config_file, checkpoint_file).backbone
        
        state_dict = self.model.blocks.state_dict()
        
#         if adapter:
        depth = 12
        dpr = [x.item() for x in torch.linspace(0, 0., depth)]
        self.model.blocks = nn.ModuleList([
            Block(
                embed_dims=768,
                num_heads=12,
                mlp_ratio=4,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=dpr[i],
                norm_cfg=dict(type='LN', eps=1e-6),
                init_values=0.,
                adapter=adapter,
                n_experts=n_experts
            ) for i in range(depth)
        ])
        self.model.blocks.load_state_dict(state_dict, strict=False)
        
    def get_blocks(self):
        return self.model.blocks
        
    def testing(self, boolean):
        for blk in self.model.blocks:
            blk.testing = boolean

    def record_count(self, boolean):
        for blk in self.model.blocks:
            blk.record_count = boolean
            
    def forward(self, x):
        """Defines the computation performed at every call.

        Args:
            x (Tensor): The input data.
        Returns:
            Tensor: The feature of the input
                samples extracted by the backbone.
        """
        b, _, _, h, w = x.shape
        h //= self.model.patch_size
        w //= self.model.patch_size
        x = self.model.patch_embed(x)[0]
        if (h, w) != self.model.grid_size:
            pos_embed = self.model.pos_embed.reshape(-1, *self.model.grid_size,
                                               self.model.embed_dims)
            pos_embed = pos_embed.permute(0, 3, 1, 2)
            pos_embed = F.interpolate(
                pos_embed, size=(h, w), mode='bicubic', align_corners=False)
            pos_embed = pos_embed.permute(0, 2, 3, 1).flatten(1, 2)
            pos_embed = pos_embed.reshape(1, -1, self.model.embed_dims)
        else:
            pos_embed = self.model.pos_embed

        x = x + pos_embed
        x = self.model.pos_drop(x)
        
        for i, blk in enumerate(self.model.blocks):
            x = blk(x)

        x = self.model.norm(x)

        return x.mean(dim=1) 
