import cv2
import copy
import logging
import numpy as np
import torch
from torch import nn
import torch.utils.model_zoo as model_zoo
from torch.autograd import Variable
import torch.nn.functional as F
from itertools import chain
from inclearn.lib import factory

logger = logging.getLogger(__name__)


class BasicNet(nn.Module):

    def __init__(
        self,
        dataset_name,
        n_classes,
        modalities, 
        device,
        **kwargs
    ):
        super(BasicNet, self).__init__()
        self.device = device
        self._task = -1
        
        self._n_classes = n_classes
        self.modalities = modalities
        self.encoders, self.encoders_freeze, self.total_dims = self._setup_encoder(dataset_name, self.device, self.modalities, **kwargs)

    def _setup_encoder(self, dataset_name, device, modality, **kwargs):
        return _get_encoders(dataset_name, device, modality)
    
    @property
    def features_dim(self):
        return self.total_dims
        
    def new_task(self, new_classes=None):
        self._task += 1
    
    def extract(self, inputs):
        outputs = {}
        features = []
        for modality in self.modalities:
            outputs[f"features_{modality}"] = self.encoders[modality](inputs[modality])                    
            features.append(outputs[f"features_{modality}"])
        outputs["features_fused"] = torch.cat(features, dim=1)           
        return outputs
        
    def eval(self):
        for _, e in self.encoders.items():
            e.eval()

    def train(self):
        for _, e in self.encoders.items():
            e.train()
            
    def on_task_end(self):
        pass

    def on_epoch_end(self):
        pass

    def forward(self, inputs):
        raise NotImplementedError        

    def freeze(self, trainable=False):            
        for k, m in self.encoders.items():
            for name, param in m.named_parameters():
                if k in self.encoders_freeze and name in self.encoders_freeze[k]:
                    continue
                param.requires_grad = trainable

            if not trainable:
                m.eval()
            else:
                m.train()

        return self

    def get_group_parameters(self):
        groups = {}
        
        for key, item in self.encoders.items():
            groups[f"encoder_{key}"] = [p for k, p in item.named_parameters() if k not in self.encoders_freeze[key]] #item.parameters()
            
        return groups

    def copy(self):
        return copy.deepcopy(self)
    
    def save(self, path):
        save_states = {}
        for key, item in self.encoders.items():
            save_states[f"encoder_{key}"] = item.state_dict()
        
        torch.save(save_states, path)      

    def load(self, path):
        save_states = torch.load(path)        
        for key, item in self.encoders.items():
            item.load_state_dict(save_states[f"encoder_{key}"])        



def _get_encoders(dataset_name, device, modalities):
    dataset_name = dataset_name.lower().strip()
    assert modalities is not None
    
    inputs = {}
    freeze = {}
    total_dims = 0    
    if dataset_name == 'ave' or dataset_name == 'kitchen':
        from inclearn.backbones.audioMAE import get_model as AudioModel 
        from mmaction.apis import init_recognizer        

        audio_encoder = AudioModel(length=1024 if dataset_name=='ave' else 256) 
        audio_checkpoint = torch.load('pretrained/audioMAE_pretrained.pth', map_location='cpu')['model']
        if dataset_name == 'kitchen':
            interp_pos_embed = torch.nn.functional.interpolate(audio_checkpoint['pos_embed'].permute(0, 2, 1)[:,:,1:], size=audio_encoder.patch_embed.num_patches, mode='linear').permute(0,2,1)
            audio_checkpoint['pos_embed'] = torch.cat([audio_checkpoint['pos_embed'][:,0:1],interp_pos_embed], dim=1)
        
        audio_encoder.load_state_dict(audio_checkpoint, strict=False)
            
        inputs['audio'] = audio_encoder.to(device)
                
        from inclearn.backbones.videoMAE import VideoMAE
        visual_encoder = VideoMAE()     
        inputs['visual'] = visual_encoder.to(device)

        freeze = {'visual': [], 'audio': []}
        total_dims = {'visual': 768, 'audio': 768}
        return inputs, freeze, total_dims        
        
    elif dataset_name == 'uestc-mmea':
        from inclearn.backbones.MonoSelfPAB import MonoSelfPAB
        from mmaction.apis import init_recognizer        
        
        ckpt = torch.load('pretrained/MonoSelfPAB_upstream_model.ckpt', map_location=lambda storage, loc: storage)
        inertial_encoder = MonoSelfPAB()
        inertial_encoder.load_state_dict(ckpt['state_dict'], strict=False)
        inputs['inertial'] = inertial_encoder.to(device)

        from inclearn.backbones.videoMAE import VideoMAE
        visual_encoder = VideoMAE()     
        inputs['visual'] = visual_encoder.to(device)

        freeze = {'visual': [], 'inertial': []}
        total_dims = {'visual': 768, 'inertial': 1500}
        return inputs, freeze, total_dims        
        
    elif dataset_name == 'samsemo':
        from inclearn.backbones.bert import Bert
        from inclearn.backbones.wav2vec import Wav2Vec2Bert
        from inclearn.backbones.marlin import MarlinEncoder
        
        inputs['audio'] = Wav2Vec2Bert().to(device)
        
        inputs['text'] = Bert().to(device)
        
        visual_encoder = MarlinEncoder()
        visual_checkpoint = torch.load('pretrained/marlin_vit_base_ytf.encoder.pt', map_location="cpu")
        visual_encoder.load_state_dict({key.replace('encoder.', ''): value for key, value in visual_checkpoint.items()})        
        inputs['visual'] = visual_encoder.to(device)
        
        freeze = {'visual': [], 'audio': [], 'text': []}
        total_dims = {'visual': 768, 'audio': 1024, 'text': 768}
        return inputs, freeze, total_dims        
    
            
    else:
        raise NotImplementedError("Unknown dataset {}.".format(dataset_name))
