import torch
import torch.nn as nn
from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertEncoder, Wav2Vec2BertEncoderLayer
from transformers import Wav2Vec2BertModel
from .adapter import Adapter, Gating

class Wav2Vec2BertEncoderLayer(Wav2Vec2BertEncoderLayer):
    """Conformer block based on https://arxiv.org/abs/2005.08100."""

    def __init__(self, config, adapter=False, n_experts=1):
        super().__init__(config)
        
        self.n_experts = n_experts
        self.adapter_list = None
        self.router = None
        self.adaptmlp = None
        if adapter:
            if n_experts > 1:
                self.router = Gating(config.hidden_size, n_experts, top_k=2)

                self.adapter_list = nn.ModuleList()
                for _ in range(n_experts):
                    self.adapter_list.append(
                        Adapter(
                            d_model=config.hidden_size,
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
                    d_model=config.hidden_size, dropout=0.1, bottleneck=64,
                    init_option='lora',
                    adapter_scalar=0.1,
                    adapter_layernorm_option='none',
                )

    def reset_counter(self):
        self.choosen_count[:] = 0       
        
    def forward(
        self,
        hidden_states,
        attention_mask = None,
        relative_position_embeddings = None,
        output_attentions = False,
        conv_attention_mask = None,
    ):
        hidden_states = hidden_states

        # 1. Feed-Forward 1 layer
        residual = hidden_states
        hidden_states = self.ffn1_layer_norm(hidden_states)
        hidden_states = self.ffn1(hidden_states)
        hidden_states = hidden_states * 0.5 + residual
        residual = hidden_states

        # 2. Self-Attention layer
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states, attn_weigts = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            relative_position_embeddings=relative_position_embeddings,
            output_attentions=output_attentions,
        )
        hidden_states = self.self_attn_dropout(hidden_states)
        hidden_states = hidden_states + residual

        if self.adaptmlp is not None:
            y = self.adaptmlp(hidden_states, add_residual=False)
        elif self.adapter_list is not None:
            part_sizes, gates, batch_index, nonzero_gates = self.router(
                [hidden_states], train=(not self.testing) and (not self.record_count)
            ) 
            if self.record_count:
                nonzero_indices = torch.nonzero(gates)
                counter = Counter(nonzero_indices[:, 1].tolist())
                for number, count in counter.items():
                    self.choosen_count[number] = self.choosen_count[number] + count

            x_exp = self.router.dispatch([hidden_states], batch_index, part_sizes)[0]

            exp_out = []
            for j in range(self.n_experts):
                if part_sizes[j] > 0:
                    exp_out.append(self.adapter_list[j](x_exp[j], add_residual=False))

            y = self.router.combine(
                    [exp_out], gates, batch_index, nonzero_gates
            )[0]
        
        
        # 3. Convolutional Layer
        residual = hidden_states
        hidden_states = self.conv_module(hidden_states, attention_mask=conv_attention_mask)
        hidden_states = residual + hidden_states

        # 4. Feed-Forward 2 Layer
        residual = hidden_states
        hidden_states = self.ffn2_layer_norm(hidden_states)
        hidden_states = self.ffn2(hidden_states)
        hidden_states = hidden_states * 0.5 + residual
        hidden_states = self.final_layer_norm(hidden_states)

        if self.adaptmlp is not None or self.adapter_list is not None:
            hidden_states = hidden_states + y
        
        return hidden_states, attn_weigts


class Wav2Vec2BertEncoder(Wav2Vec2BertEncoder):
    def __init__(self, config, adapter=False, n_experts=1):
        super().__init__(config)

        self.layers = nn.ModuleList([Wav2Vec2BertEncoderLayer(config, adapter=adapter, n_experts=n_experts) for _ in range(config.num_hidden_layers)])


class Wav2Vec2BertModel(Wav2Vec2BertModel):
    def __init__(self, config, adapter=False, n_experts=1):
        super().__init__(config)
        self.encoder = Wav2Vec2BertEncoder(config, adapter, n_experts=n_experts)

        # Initialize weights and apply final processing
        self.post_init()


class Wav2Vec2Bert(nn.Module):

    def __init__(
        self,
        adapter=False, 
        n_experts=1,        
        **kwargs
    ):
        super(Wav2Vec2Bert, self).__init__()

        self.out_dim = 1024
        
        self.model = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0", adapter=adapter, n_experts=n_experts)
                
    def get_blocks(self):
        return self.model.encoder.layers     
    
    def testing(self, boolean):
        for blk in self.model.encoder.layers:
            blk.testing = boolean

    def record_count(self, boolean):
        for blk in self.model.encoder.layers:
            blk.record_count = boolean    
            
    def forward(self, inputs):
        output = self.model(**inputs)["last_hidden_state"]
                
        return output.mean(dim=1)
