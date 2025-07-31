from typing import Optional, List

from collections import Counter
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from inclearn.lib.network.mlp import MLP
from .adapter import CrossModalExpert, Gating

class MMEncoder(nn.Module):
    
    def __init__(
        self,
        device,
        n_experts=1,
        **kwargs
    ):
        
        super(MMEncoder, self).__init__()
        self.device = device
        self.n_experts = n_experts
        
        self._setup_backbones()
        
        self.router_list = nn.ModuleList()
        for _ in range(self.layers):
            self.router_list.append(Gating(self.out_dim, self.n_experts, top_k=2).to(self.device))
            
        self.adapter_list = nn.ModuleList()
        self.choosen_count_list = []
        for _ in range(self.layers):
            layer_adapter = nn.ModuleList()
            for _ in range(n_experts):
                layer_adapter.append(
                    CrossModalExpert(
                        modalities=self.modalities,
                        dims=[self.modality_dims[m] for m in self.modalities],
                        dropout=0.1, bottleneck=64,
                        init_option='lora',
                        adapter_scalar=0.1,
                        adapter_layernorm_option='none',
                    )
                )
            self.adapter_list.append(layer_adapter)
        
            self.choosen_count_list.append(torch.zeros([n_experts]))

    def _setup_backbones(self):
        raise NotImplementedError        
        
    def reset_counter(self):
        for i in range(self.layers):
            self.choosen_count_list[i][:] = 0 
            
    def visual_layer(self, layer, inputs):
        raise NotImplementedError        
                        
    def audio_layer(self, layer, inputs):
        raise NotImplementedError        
    
    def visual_embedding(self, inputs):
        raise NotImplementedError        
        
    def audio_embedding(self, inputs):
        raise NotImplementedError        

    def forward_layers(self, visual=None, audio=None, text=None, inertial=None, testing=False, record_count=False):
        raise NotImplementedError        
        
    def forward(self, inputs, testing=False, record_count=False):
        visual, audio, text, inertial = None, None, None, None
        if 'visual' in self.modality_dims:
            visual = self.visual_embedding(inputs['visual'])
        if 'audio' in self.modality_dims:
            audio = self.audio_embedding(inputs['audio'])
        if 'text' in self.modality_dims:
            text = self.text_embedding(inputs['text'])
        if 'inertial' in self.modality_dims:
            inertial = self.inertial_embedding(inputs['inertial'])

        return self.forward_layers(
            visual=visual, audio=audio, text=text, inertial=inertial, 
            testing=testing, record_count=record_count
        )



class MMEncoder_AVE(MMEncoder):
    
    def __init__(
        self,
        device,
        n_experts=1,
        **kwargs
    ):
        
        super(MMEncoder_AVE, self).__init__(device, n_experts, **kwargs)

    def _setup_backbones(self):

        from .audioMAE import get_model as AudioModel 
        from mmaction.apis import init_recognizer        

        self.audio = AudioModel() 
        audio_checkpoint = torch.load('pretrained/audioMAE_pretrained.pth', map_location='cpu')['model']
        self.audio.load_state_dict(audio_checkpoint, strict=False)

        config_file = 'pretrained/configs/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py'
        checkpoint_file = 'pretrained/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-860a3cd3.pth'
        self.visual = init_recognizer(config_file, checkpoint_file).backbone

        self.modality_dims = {'visual': 768, 'audio': 768}
        self.modalities = ['visual', 'audio']
        self.out_dim = 768 + 768 
        self.layers = 12
        
    def visual_layer(self, layer, inputs):
        return self.visual.blocks[layer](inputs)
                        
    def audio_layer(self, layer, inputs):
        return self.audio.blocks[layer](inputs)
    
    def visual_embedding(self, inputs):
        x = self.visual.patch_embed(inputs)[0]
        x = x + self.visual.pos_embed
        x = self.visual.pos_drop(x)        
        return x     
        
    def audio_embedding(self, inputs):
        B = inputs.shape[0]
        emb = self.audio.patch_embed(inputs)
        emb = emb + self.audio.pos_embed[:, 1:, :]
        
        cls_token = self.audio.cls_token + self.audio.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        emb = torch.cat((cls_tokens, emb), dim=1)
        emb = self.audio.pos_drop(emb)       
        
        return emb        
        
    def forward_layers(self, visual, audio, text=None, inertial=None, testing=False, record_count=False):
        all_gates = []
        for i in range(self.layers):
            part_sizes, gates, batch_index, nonzero_gates = self.router_list[i](
                [visual, audio], train=(not testing) and (not record_count)
            ) 
            all_gates.append(gates)

            if record_count:
                nonzero_indices = torch.nonzero(gates)
                counter = Counter(nonzero_indices[:, 1].tolist())
                for number, count in counter.items():
                    self.choosen_count_list[i][number] = self.choosen_count_list[i][number] + count

            visual_exp = self.router_list[i].dispatch([visual], batch_index, part_sizes)[0]
            audio_exp = self.router_list[i].dispatch([audio], batch_index, part_sizes)[0]

            exp_out = []
            for j in range(self.n_experts):
                if part_sizes[j] > 0:
                    exp_out.append(self.adapter_list[i][j]({'visual': visual_exp[j], 'audio': audio_exp[j]}, add_residual=False))

            exp_out = list(zip(*exp_out))   
            visual_res, audio_res = self.router_list[i].combine(
                exp_out, gates, batch_index, nonzero_gates
            )

            visual = self.visual_layer(i, visual)
            audio = self.audio_layer(i, audio)

            visual = visual + visual_res
            audio = audio + audio_res                                    

        visual_output = self.visual.norm(visual).mean(dim=1)
        audio_output = self.audio.norm(audio).mean(dim=1)
        
        return {'features_visual': visual_output, 'features_audio': audio_output, 'gates': torch.stack(all_gates, dim=1)}



class MMEncoder_UESTCMMEA(MMEncoder):
    
    def __init__(
        self,
        device,
        n_experts=1,
        **kwargs
    ):
        
        super(MMEncoder_UESTCMMEA, self).__init__(device, n_experts, **kwargs)

    def _setup_backbones(self):

        from .MonoSelfPAB import MonoSelfPAB
        from mmaction.apis import init_recognizer        
        
        ckpt = torch.load('pretrained/MonoSelfPAB_upstream_model.ckpt', map_location=lambda storage, loc: storage)
        self.inertial = MonoSelfPAB()
        self.inertial.load_state_dict(ckpt['state_dict'], strict=False)

        config_file = 'pretrained/configs/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py'
        checkpoint_file = 'pretrained/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-860a3cd3.pth'
        self.visual = init_recognizer(config_file, checkpoint_file).backbone

        self.modality_dims = {'visual': 768, 'inertial': 1500}
        self.modalities = ['visual', 'inertial']
        self.out_dim = 768 + 1500 
        self.layers = 4
        
    def visual_layer(self, layer, inputs):
        for l in range(layer*3, (layer+1)*3):
            inputs = self.visual.blocks[l](inputs) 
        return inputs
                        
    def inertial_layer(self, layer, inputs):
        return self.inertial.transformer_encoder.layers[layer](inputs)
    
    def visual_embedding(self, inputs):
        x = self.visual.patch_embed(inputs)[0]
        x = x + self.visual.pos_embed
        x = self.visual.pos_drop(x)       
        return x     
        
    def inertial_embedding(self, inputs):
        x = self.inertial.emb(inputs)        
        return x        
        
    def forward_layers(self, visual, inertial, audio=None, text=None, testing=False, record_count=False):
        all_gates = []
        for i in range(self.layers):
            part_sizes, gates, batch_index, nonzero_gates = self.router_list[i](
                [visual, inertial], train=(not testing) and (not record_count)
            ) 
            all_gates.append(gates)

            if record_count:
                nonzero_indices = torch.nonzero(gates)
                counter = Counter(nonzero_indices[:, 1].tolist())
                for number, count in counter.items():
                    self.choosen_count_list[i][number] = self.choosen_count_list[i][number] + count

            visual_exp = self.router_list[i].dispatch([visual], batch_index, part_sizes)[0]
            inertial_exp = self.router_list[i].dispatch([inertial], batch_index, part_sizes)[0]

            exp_out = []
            for j in range(self.n_experts):
                if part_sizes[j] > 0:
                    exp_out.append(self.adapter_list[i][j]({'visual': visual_exp[j], 'inertial': inertial_exp[j]}, add_residual=False))

            exp_out = list(zip(*exp_out))   
            visual_res, inertial_res = self.router_list[i].combine(
                exp_out, gates, batch_index, nonzero_gates
            )

            visual = self.visual_layer(i, visual)
            inertial = self.inertial_layer(i, inertial)

            visual = visual + visual_res
            inertial = inertial + inertial_res                                    

        visual_output = self.visual.norm(visual).mean(dim=1)
        inertial_output = inertial.mean(dim=1)
        
        return {'features_visual': visual_output, 'features_inertial': inertial_output, 'gates': torch.stack(all_gates, dim=1)}



class MMEncoder_SAMSEMO(MMEncoder):
    
    def __init__(
        self,
        device,
        n_experts=1,
        **kwargs
    ):
        
        super(MMEncoder_SAMSEMO, self).__init__(device, n_experts, **kwargs)

    def _setup_backbones(self):

        from .bert import BertModel
        from .wav2vec import Wav2Vec2BertModel
        from .marlin import MarlinEncoder
        
        self.audio = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
        
        self.text = BertModel.from_pretrained("bert-base-multilingual-cased")
        
        self.visual = MarlinEncoder()
        visual_checkpoint = torch.load('pretrained/marlin_vit_base_ytf.encoder.pt', map_location="cpu")
        self.visual.load_state_dict({key.replace('encoder.', ''): value for key, value in visual_checkpoint.items()})        

        self.modality_dims = {'visual': 768, 'audio': 1024, 'text': 768}
        self.modalities = ['visual', 'audio', 'text']
        self.out_dim = 768+768+1024
        self.layers = 12
        
    def visual_layer(self, layer, inputs):
        return self.visual.blocks[layer](inputs)
        
    def text_layer(self, layer, hidden_states, attention_mask, layer_head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, past_key_value=None):
        layer_outputs = self.text.encoder.layer[layer](
            hidden_states,
            attention_mask,
            layer_head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            past_key_value,
            output_attentions=False,
        )

        hidden_states = layer_outputs[0]        
        return hidden_states
    
    def audio_layer(self, layer, hidden_states, attention_mask, conv_attention_mask):
        if layer == 0:
            if attention_mask is not None:
                # make sure padded tokens output 0
                hidden_states = hidden_states.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)

                # extend attention_mask
                attention_mask = 1.0 - attention_mask[:, None, None, :].to(dtype=hidden_states.dtype)
                attention_mask = attention_mask * torch.finfo(hidden_states.dtype).min
                attention_mask = attention_mask.expand(
                    attention_mask.shape[0], 1, attention_mask.shape[-1], attention_mask.shape[-1]
                )

            hidden_states = self.audio.encoder.dropout(hidden_states)
        
        for layer in self.audio.encoder.layers[2*layer:2*layer+2]:
            # add LayerDrop (see https://arxiv.org/abs/1909.11556 for description)
            dropout_probability = torch.rand([])

            skip_the_layer = True if self.training and (dropout_probability < self.audio.encoder.config.layerdrop) else False
            if not skip_the_layer:
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    relative_position_embeddings=None,
                    output_attentions=False,
                    conv_attention_mask=conv_attention_mask,
                )
                hidden_states = layer_outputs[0]
                
        return hidden_states, attention_mask
    
    def visual_embedding(self, inputs):
        emb = self.visual.patch_embedding(inputs['faces'])
        emb = self.visual.pos_embedding(emb)
        return emb        
    
    def audio_embedding(self, inputs):
        hidden_states, _ = self.audio.feature_projection(inputs["input_features"])
        hidden_states = self.audio._mask_hidden_states(
            hidden_states, 
            mask_time_indices=inputs.get("mask_time_indices", None), 
            attention_mask=inputs["attention_mask"]
        )
        
        audio_attention_mask = inputs['attention_mask']
        audio_conv_attention_mask = audio_attention_mask  
        
        return hidden_states, audio_attention_mask, audio_conv_attention_mask
        
    def text_embedding(self, inputs):
        input_ids = inputs.get('input_ids', None)
        batch_size, seq_length = inputs['input_ids'].size() if input_ids is not None else inputs['inputs_embeds'].size()[:-1]
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        past_key_values_length = past_key_values[0][0].shape[2] if inputs.get('past_key_values', None) is not None else 0
        token_type_ids = inputs.get('token_type_ids', None)
        if token_type_ids is None:
            if hasattr(self.text.embeddings, "token_type_ids"):
                buffered_token_type_ids = self.text.embeddings.token_type_ids[:, :seq_length]
                buffered_token_type_ids_expanded = buffered_token_type_ids.expand(batch_size, seq_length)
                token_type_ids = buffered_token_type_ids_expanded
            else:
                token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long, device=device)

        embedding_output = self.text.embeddings(
            input_ids=input_ids,
            position_ids=inputs.get('position_ids', None),
            token_type_ids=token_type_ids,
            inputs_embeds=inputs.get('inputs_embeds', None),
            past_key_values_length=past_key_values_length,
        )
        
        attention_mask = inputs.get('attention_mask', None)
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length + past_key_values_length), device=device)

        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        extended_attention_mask = self.text.get_extended_attention_mask(attention_mask, (batch_size, seq_length))
        encoder_extended_attention_mask = None

        # Prepare head mask if needed
        # 1.0 in head_mask indicate we keep the head
        # attention_probs has shape bsz x n_heads x N x N
        # input head_mask has shape [num_heads] or [num_hidden_layers x num_heads]
        # and head_mask is converted to shape [num_hidden_layers x batch x num_heads x seq_length x seq_length]
        head_mask = self.text.get_head_mask(inputs.get("head_mask", None), self.text.config.num_hidden_layers)        
        past_key_values = inputs.get('past_key_values', None)
        
        return embedding_output, extended_attention_mask #, head_mask, past_key_values

        
    def forward_layers(self, visual, audio, text, inertial=None, testing=False, record_count=False):
        visual_emb = visual
        audio_emb, audio_attention_mask, audio_conv_attention_mask = audio
        text_emb, text_attention_mask = text
        
        all_gates = []
        for i in range(self.layers):
            part_sizes, gates, batch_index, nonzero_gates = self.router_list[i](
                [visual_emb, audio_emb, text_emb], train=(not testing) and (not record_count)
            ) 
            all_gates.append(gates)
            
            if record_count:
                nonzero_indices = torch.nonzero(gates)
                counter = Counter(nonzero_indices[:, 1].tolist())
                for number, count in counter.items():
                    self.choosen_count_list[i][number] = self.choosen_count_list[i][number] + count

            visual_emb_exp = self.router_list[i].dispatch([visual_emb], batch_index, part_sizes)[0]
            audio_emb_exp = self.router_list[i].dispatch([audio_emb], batch_index, part_sizes)[0]
            text_emb_exp = self.router_list[i].dispatch([text_emb], batch_index, part_sizes)[0]

            exp_out = []
            for j in range(self.n_experts):
                if part_sizes[j] > 0:
                    exp_out.append(self.adapter_list[i][j]({'visual': visual_emb_exp[j], 'audio': audio_emb_exp[j], 'text': text_emb_exp[j]}, add_residual=False))

            exp_out = list(zip(*exp_out))   
            visual_emb_res, audio_emb_res, text_emb_res = self.router_list[i].combine(
                exp_out, gates, batch_index, nonzero_gates
            )

            visual_emb = self.visual_layer(i, visual_emb)
            audio_emb, audio_attention_mask = self.audio_layer(i, audio_emb, audio_attention_mask, audio_conv_attention_mask)
            text_emb = self.text_layer(i, text_emb, text_attention_mask)

            visual_emb = visual_emb + visual_emb_res
            audio_emb = audio_emb + audio_emb_res  
            text_emb = text_emb + text_emb_res

        visual_output = self.visual.norm(visual_emb.mean(dim=1))
        audio_output = audio_emb.mean(dim=1)
        text_output = text_emb.mean(dim=1)
        
        return {'features_visual': visual_output, 'features_audio': audio_output, 'features_text': text_output, 'gates': torch.stack(all_gates, dim=1)}

