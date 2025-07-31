import torch
import torch.nn as nn
from transformers.pytorch_utils import apply_chunking_to_forward
from transformers.models.bert.modeling_bert import BertEncoder, BertLayer
from transformers import BertModel
from .adapter import Adapter, Gating

class BertLayer(BertLayer):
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
        head_mask = None,
        encoder_hidden_states = None,
        encoder_attention_mask = None,
        past_key_value = None,
        output_attentions = False,
    ):
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=self_attn_past_key_value,
        )
        attention_output = self_attention_outputs[0]

        if self.adaptmlp is not None:
            y = self.adaptmlp(attention_output, add_residual=False)
        elif self.adapter_list is not None:
            part_sizes, gates, batch_index, nonzero_gates = self.router(
                [attention_output], train=(not self.testing) and (not self.record_count)
            ) 
            if self.record_count:
                nonzero_indices = torch.nonzero(gates)
                counter = Counter(nonzero_indices[:, 1].tolist())
                for number, count in counter.items():
                    self.choosen_count[number] = self.choosen_count[number] + count

            x_exp = self.router.dispatch([attention_output], batch_index, part_sizes)[0]

            exp_out = []
            for j in range(self.n_experts):
                if part_sizes[j] > 0:
                    exp_out.append(self.adapter_list[j](x_exp[j], add_residual=False))

            y = self.router.combine(
                    [exp_out], gates, batch_index, nonzero_gates
            )[0]
        
        # if decoder, the last output is tuple of self-attn cache
        if self.is_decoder:
            outputs = self_attention_outputs[1:-1]
            present_key_value = self_attention_outputs[-1]
        else:
            outputs = self_attention_outputs[1:]  # add self attentions if we output attention weights

        cross_attn_present_key_value = None
        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError(
                    f"If `encoder_hidden_states` are passed, {self} has to be instantiated with cross-attention layers"
                    " by setting `config.add_cross_attention=True`"
                )

            # cross_attn cached key/values tuple is at positions 3,4 of past_key_value tuple
            cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None
            cross_attention_outputs = self.crossattention(
                attention_output,
                attention_mask,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                cross_attn_past_key_value,
                output_attentions,
            )
            attention_output = cross_attention_outputs[0]
            outputs = outputs + cross_attention_outputs[1:-1]  # add cross attentions if we output attention weights

            # add cross-attn cache to positions 3,4 of present_key_value tuple
            cross_attn_present_key_value = cross_attention_outputs[-1]
            present_key_value = present_key_value + cross_attn_present_key_value

        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, attention_output
        )
        if self.adaptmlp is not None or self.adapter_list is not None:
            layer_output = layer_output + y
        
        outputs = (layer_output,) + outputs

        # if decoder, return the attn key/values as the last output
        if self.is_decoder:
            outputs = outputs + (present_key_value,)

        return outputs

    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output



class BertEncoder(BertEncoder):
    def __init__(self, config, adapter=False, n_experts=1):
        super().__init__(config)
        self.layer = nn.ModuleList([BertLayer(config, adapter=adapter, n_experts=n_experts) for _ in range(config.num_hidden_layers)])



class BertModel(BertModel):
    def __init__(self, config, add_pooling_layer=True, adapter=False, n_experts=1):
        super().__init__(config, add_pooling_layer)
        self.encoder = BertEncoder(config, adapter=adapter, n_experts=n_experts)

        # Initialize weights and apply final processing
        self.post_init()


class Bert(nn.Module):

    def __init__(
        self,
        adapter=False,
        n_experts=1,
        **kwargs
    ):
        super(Bert, self).__init__()

        self.out_dim = 768
        
        self.model = BertModel.from_pretrained("bert-base-multilingual-cased", adapter=adapter, n_experts=n_experts)
                
    def get_blocks(self):
        return self.model.encoder.layer     
    
    def testing(self, boolean):
        for blk in self.model.encoder.layer:
            blk.testing = boolean

    def record_count(self, boolean):
        for blk in self.model.encoder.layer:
            blk.record_count = boolean    
            
    def forward(self, inputs):
        output = self.model(**inputs)["last_hidden_state"]
        return output.mean(dim=1)
