import torch
import torch.nn as nn
import numpy as np
import math
import einops
from .adapter import Adapter, Gating


# +
class AbsolutePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.0, max_len=10000, batch_first=True):
        '''Sinusoidal positional encoding

        Source: https://pytorch.org/tutorials/beginner/transformer_tutorial.html

        Parameters
        ----------
        d_model (int): input dimension
        dropout (float):  random zeroes input elements with probab. dropout
        max_len (int): max sequence length
        batch_first (bool): If True, then the input and output tensors are
            provided as (batch, seq, feature). Default: True (batch, seq, feature).

        '''
        super().__init__()
        self.dropout_prob = dropout
        self.dropout = torch.nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        if batch_first:
            pe = einops.rearrange(pe,'S B D -> B S D')
        self.register_buffer('pe', pe)
        self.batch_first = batch_first

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
                if batch_first else [batch_size, seq_len, embedding_dim]
        """
        if type(x) == list:
            x, _ = x  # Drop timestamp here
        if not self.batch_first:
            pe = self.pe[:x.size(0)]
        else:
            pe = self.pe[:,:x.size(1)]
        if self.dropout_prob!=0.0:
            return self.dropout(pe)
        else:
            return pe


class InputEmbeddingPosEncoding(nn.Module):
    def __init__(self, args):
        '''Combined InputEmbedding and PositionalEncoding in one module'''
        super().__init__()
        self.lin_proj_layer = torch.nn.Linear(
            in_features=args['input_dim'],
            out_features=args['d_model']
        )
        self.pos_encoder = AbsolutePositionalEncoding(
            d_model=args['d_model'],
            dropout=0.0
        )

    def forward(self, x):
        pe_x = self.pos_encoder(x)
        x = self.lin_proj_layer(x[0] if type(x)==list else x)
        return x + pe_x  # Input embedding + positional encoding



# +
class TransformerEncoderLayer(nn.TransformerEncoderLayer):
    '''Own TransformerEncoderLayer implementation to return attention weights'''
    def __init__(self, adapter=False, n_experts=1, **kwargs):
        super().__init__(**kwargs)
        
        self.adaptmlp = None
        self.adapter_list = None
        self.router = None
        self.n_experts = n_experts
        if adapter:
            if n_experts > 1:
                self.router = Gating(kwargs['d_model'], n_experts, top_k=2)

                self.adapter_list = nn.ModuleList()
                for _ in range(n_experts):
                    self.adapter_list.append(
                        Adapter(
                            d_model=kwargs['d_model'],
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
                    d_model=kwargs['d_model'], dropout=0.1, bottleneck=64,
                    init_option='lora',
                    adapter_scalar=0.1,
                    adapter_layernorm_option='none',
                )

    def reset_counter(self):
        self.choosen_count[:] = 0
                
    def forward(self, src, src_mask=None,
                src_key_padding_mask=None,
                output_attention=False):
        '''Adapted forward to return attention weights if needed'''
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        if (self.adapter_list is None and self.adaptmlp is None and 
            src.dim() == 3 and not self.norm_first and not self.training and
            self.self_attn.batch_first and
            self.self_attn._qkv_same_embed_dim and self.activation_relu_or_gelu and
            self.norm1.eps == self.norm2.eps and
            ((src_mask is None and src_key_padding_mask is None)
             if src.is_nested
             else (src_mask is None or src_key_padding_mask is None))):
            tensor_args = (
                src,
                self.self_attn.in_proj_weight,
                self.self_attn.in_proj_bias,
                self.self_attn.out_proj.weight,
                self.self_attn.out_proj.bias,
                self.norm1.weight,
                self.norm1.bias,
                self.norm2.weight,
                self.norm2.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )
            if (not torch.overrides.has_torch_function(tensor_args) and
                    # We have to use a list comprehension here because TorchScript
                    # doesn't support generator expressions.
                    all([(x.is_cuda or 'cpu' in str(x.device)) for x in tensor_args]) and
                    (not torch.is_grad_enabled() or all([not x.requires_grad for x in tensor_args]))):
                return torch._transformer_encoder_layer_fwd(
                    src,
                    self.self_attn.embed_dim,
                    self.self_attn.num_heads,
                    self.self_attn.in_proj_weight,
                    self.self_attn.in_proj_bias,
                    self.self_attn.out_proj.weight,
                    self.self_attn.out_proj.bias,
                    self.activation_relu_or_gelu == 2,
                    False,  # norm_first, currently not supported
                    self.norm1.eps,
                    self.norm1.weight,
                    self.norm1.bias,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.linear1.weight,
                    self.linear1.bias,
                    self.linear2.weight,
                    self.linear2.bias,
                    src_mask if src_mask is not None else src_key_padding_mask,
                )
        x = src
        if self.norm_first:
            sa, aw = self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + sa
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
            
            x = x + self._ff_block(self.norm2(x))
            
            if self.adaptmlp is not None or self.adapter_list is not None:
                x = x + y
            
        else:
            sa, aw = self._sa_block(x, src_mask, src_key_padding_mask)
            x = self.norm1(x + sa)
            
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
            
            x = self.norm2(x + self._ff_block(x))
            
            if self.adaptmlp is not None or self.adapter_list is not None:
                x = x + y

        if output_attention:
            return x, aw
        else:
            return x

    # self-attention block
    def _sa_block(self, x, attn_mask, key_padding_mask):
        x, aw = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=True,
                           average_attn_weights=False)
        return self.dropout1(x), aw


class TransformerEncoder(nn.TransformerEncoder):
    '''Own TransformerEncoder implementation to return attention weights'''

    def forward(self, src, mask=None, src_key_padding_mask=None, output_attention=False):
        '''Extended forward of nn.TransformerEncoder to return attention_weights if needed'''
        output = src
        convert_to_nested = False
        first_layer = self.layers[0]
        if isinstance(first_layer, torch.nn.TransformerEncoderLayer):
            if (not first_layer.norm_first and not first_layer.training and
                    first_layer.self_attn.batch_first and
                    first_layer.self_attn._qkv_same_embed_dim and first_layer.activation_relu_or_gelu and
                    first_layer.norm1.eps == first_layer.norm2.eps and
                    src.dim() == 3 and self.enable_nested_tensor) :
                if src_key_padding_mask is not None and not output.is_nested and mask is None:
                    tensor_args = (
                        src,
                        first_layer.self_attn.in_proj_weight,
                        first_layer.self_attn.in_proj_bias,
                        first_layer.self_attn.out_proj.weight,
                        first_layer.self_attn.out_proj.bias,
                        first_layer.norm1.weight,
                        first_layer.norm1.bias,
                        first_layer.norm2.weight,
                        first_layer.norm2.bias,
                        first_layer.linear1.weight,
                        first_layer.linear1.bias,
                        first_layer.linear2.weight,
                        first_layer.linear2.bias,
                    )
                    if not torch.overrides.has_torch_function(tensor_args):
                        if not torch.is_grad_enabled() or all([not x.requires_grad for x in tensor_args]):
                            if output.is_cuda or 'cpu' in str(output.device):
                                convert_to_nested = True
                                output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not())
        attention_weights = []
        for mod in self.layers:
            if convert_to_nested:
                output = mod(output, src_mask=mask,
                             output_attention=output_attention)
            else:
                output = mod(output, src_mask=mask,
                             src_key_padding_mask=src_key_padding_mask,
                             output_attention=output_attention)
            if output_attention:
                output, aw = output
                attention_weights.append(aw)

        if convert_to_nested:
            output = output.to_padded_tensor(0.)

        if self.norm is not None:
            output = self.norm(output)
            
        if output_attention:
            return output, attention_weights
        else:
            return output


# -

class _MLP(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        '''MLP implementation

        and output layer with linear activation

        '''
        super().__init__()
        layers = OrderedDict()
        layers['out_layer'] = torch.nn.Linear(
            in_features=input_dim,
            out_features=output_dim
        )
        self.mlp = torch.nn.Sequential(layers)

    def forward(self, x):
        return self.mlp(x)


# +
class TransformerEncoderNetwork(nn.Module):
    def __init__(self, **kwargs):
        super(TransformerEncoderNetwork, self).__init__()

        self.emb = InputEmbeddingPosEncoding(kwargs)
        encoder_layer = TransformerEncoderLayer(
            d_model=kwargs['d_model'],
            nhead=kwargs['nhead'],
            dim_feedforward=kwargs['dim_feedforward'],
            dropout=kwargs['dropout'],
            activation='relu',
            batch_first=True,
            adapter=kwargs['adapter'],
            n_experts=kwargs['n_experts']            
        )
        self.transformer_encoder = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=kwargs['n_encoder_layers']
        )
        
#         self.prediction_head = _MLP(
#                 num_layers=1,
#                 input_dim=kwargs['input_dim'],
#                 hidden_dim=None,
#                 output_dim=kwargs['d_model']
#             )
        
    def get_blocks(self):
        return self.transformer_encoder.layers
        
    def testing(self, boolean):
        for blk in self.transformer_encoder.layers:
            blk.testing = boolean

    def record_count(self, boolean):
        for blk in self.transformer_encoder.layers:
            blk.record_count = boolean
        
    def forward(self, x, output_attention=False):
        x = self.emb(x)
        x = self.transformer_encoder(
            x,
            output_attention=output_attention
        )
#         x = self.prediction_head(x)
        if output_attention:
            x, attention_weights = x
        return x.mean(dim=1)


# -

def MonoSelfPAB(adapter=False, n_experts=1, **kwargs):
    model = TransformerEncoderNetwork(
        d_model=1500, nhead=6, n_encoder_layers=4, dim_feedforward=2048, dropout=0.1,
        input_dim=78, adapter=adapter, n_experts=n_experts
    )
    return model
