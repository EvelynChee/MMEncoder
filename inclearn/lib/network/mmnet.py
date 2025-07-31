import math
import cv2
import copy
import logging
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from inclearn.lib.network.basenet import BasicNet
from inclearn.lib.network.mlp import MLP

logger = logging.getLogger(__name__)


class MMNet(BasicNet):

    def __init__(
        self,
        dataset_name,
        n_classes,
        modalities, 
        device,
        **kwargs
    ):
        super(MMNet, self).__init__(dataset_name, n_classes, modalities, device, **kwargs)
        
        self.fusion = MLP(input_dim=1024*len(self.modalities), hidden_dims=[2048,1024], input_dropout=0.3).to(self.device)
        self.classifier = nn.Linear(1024, n_classes).to(self.device)
        self.projectors = nn.ModuleDict({m: nn.Linear(self.total_dims[m], 1024).to(self.device) for m in self.modalities})
        
        self.to(self.device)
                
        self.freeze_adapter_list = []
        
    def _setup_encoder(self, dataset_name, device, modality, **kwargs):
        return _get_encoders(dataset_name, device, kwargs['n_experts'])
        

    def train(self):
        self.encoders.eval()
        self.encoders.router_list.train()
        for i in range(self.encoders.layers):
            for j in range(self.encoders.n_experts):
                if (i,j) not in self.freeze_adapter_list:
                    self.encoders.adapter_list[i][j].train()
        
        self.classifier.train()        
        self.fusion.train()
        self.projectors.train()
        
    def eval(self):
        self.encoders.eval()
        self.classifier.eval()
        
        self.fusion.eval()
        self.projectors.eval()
        
    def new_task(self, new_classes=None):
        self._task += 1
        
        for i in range(self.encoders.layers):
            for j in range(self.encoders.n_experts):
                if (i,j) not in self.freeze_adapter_list:
                    self.encoders.adapter_list[i][j].requires_grad_(True)
                else:
                    self.encoders.adapter_list[i][j].requires_grad_(False)
                        
    def forward(self, inputs, testing=False, record_count=False, output_classifier=True):
        outputs = self.encoders(inputs, testing=testing, record_count=record_count)
        
        for m in self.modalities:
            outputs[f'features_{m}'] = self.projectors[m](outputs[f'features_{m}'])
            
        outputs['features_fused'] = self.fusion(torch.cat([F.normalize(outputs[f'features_{m}'], dim=1) for m in self.modalities], dim=1))
        
        if output_classifier:
            outputs['logits'] = self.classifier(outputs['features_fused'])
        
        return outputs    
    
    def get_group_parameters(self):
        groups = {}
                
        groups["classifier"] = self.classifier.parameters()
        groups["encoder"] = [p for k, p in self.encoders.named_parameters() if p.requires_grad] #item.parameters()
        groups['fusion'] = self.fusion.parameters()
        groups['projector'] = self.projectors.parameters()
            
        return groups

    def freeze_adapter(self):        
        for i in range(self.encoders.layers):
            count = self.encoders.choosen_count_list[i]
            top_indices = torch.where(count > 0.1*(count.sum()//2))[0]

            for j in range(len(top_indices)):
                if (i, top_indices[j].item()) not in self.freeze_adapter_list:
                    self.freeze_adapter_list.append((i, top_indices[j].item()))
                    
        logger.info(f"Frozen adapters: {sorted(self.freeze_adapter_list)}")
                    
    
    def save(self, path):
        save_states = {
            'classifier': self.classifier.state_dict(), 
            'encoder': self.encoders.state_dict(),
            'fusion': self.fusion.state_dict(),
            'projector': self.projectors.state_dict()
        }    
        save_states['frozen_adapter_list'] = self.freeze_adapter_list
                        
        torch.save(save_states, path)      

    def load(self, path):
        save_states = torch.load(path)
    
        self.fusion.load_state_dict(save_states['fusion'])
        self.classifier.load_state_dict(save_states['classifier'])
        self.encoders.load_state_dict(save_states['encoder'])
        self.projectors.load_state_dict(save_states['projector'])


# +
def _get_encoders(dataset_name, device, n_epxerts):
    dataset_name = dataset_name.lower().strip()
    
    from inclearn.backbones import mmencoder
    if dataset_name == 'ave':
        logger.info("Loading visual-audio encoder")
        encoder = mmencoder.MMEncoder_AVE(n_experts=n_epxerts, device=device)
    elif dataset_name == 'uestc-mmea':
        logger.info("Loading visual-inertial encoder")
        encoder = mmencoder.MMEncoder_UESTCMMEA(n_experts=n_epxerts, device=device)
    elif dataset_name == 'samsemo':
        logger.info("Loading visual[face]-audio-text encoder")
        encoder = mmencoder.MMEncoder_SAMSEMO(n_experts=n_epxerts, device=device)
    else:
        raise NotImplementedError("Unknown dataset {}.".format(dataset_name))        
        
    freeze = []
    for k, p in encoder.named_parameters():
        if 'adapter_list' in k or 'router_list' in k:
            p.requires_grad = True
        else:
            p.requires_grad = False   
            freeze.append(k)                

    return encoder.to(device), freeze, encoder.modality_dims
    

