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


class FusionNet(BasicNet):

    def __init__(
        self,
        dataset_name,
        n_classes,
        modalities, 
        device,
        **kwargs
    ):
        super(FusionNet, self).__init__(dataset_name, n_classes, modalities, device, **kwargs)
        
        self.projectors = nn.ModuleDict({m: nn.Linear(self.total_dims[m], 1024).to(self.device) for m in self.modalities})        
        self.fusion = MLP(input_dim=1024*len(self.modalities), hidden_dims=[2048,1024], input_dropout=0.3).to(self.device)
        self.classifier = nn.Linear(1024, n_classes).to(self.device)
        
        self.to(self.device)

    def eval(self):
        self.fusion.eval()
        self.classifier.eval()
        self.projectors.eval()
        for _, e in self.encoders.items():
            e.eval()
        
    def train(self):
        self.fusion.train()
        self.classifier.train()
        self.projectors.train()
        for _, e in self.encoders.items():
            e.eval()
            
    def forward(self, inputs):
        outputs = self.extract(inputs)
        features = []
        for modality in self.modalities:
            outputs[f"features_{modality}"] = self.projectors[modality](outputs[f"features_{modality}"])
            features.append(F.normalize(outputs[f"features_{modality}"], dim=1))
        outputs["features_fused"] = self.fusion(torch.cat(features, dim=1))
        outputs["logits"] = self.classifier(outputs["features_fused"])
           
        return outputs

    def get_group_parameters(self):
        groups = {}
        groups["classifier"] = self.classifier.parameters()
        groups['fusion'] = self.fusion.parameters()
        groups['projector'] = self.projectors.parameters()        
        for key, item in self.encoders.items():
            groups[f"encoder_{key}"] = [p for k, p in item.named_parameters() if p.requires_grad] #item.parameters()
            
        return groups
    
    
    def save(self, path):
        save_states = {
            'fusion': self.fusion.state_dict(), 
            'classifier': self.classifier.state_dict(), 
            'projector': self.projectors.state_dict(), 
        }
        for key, item in self.encoders.items():
            save_states[f"encoder_{key}"] = item.state_dict()
        
        torch.save(save_states, path)      

    def load(self, path):
        save_states = torch.load(path)
        
        self.fusion.load_state_dict(save_states['fusion'])
        self.classifier.load_state_dict(save_states['classifier'])
        self.projectors.load_state_dict(save_states['projector'])
        
        for key, item in self.encoders.items():
            item.load_state_dict(save_states[f"encoder_{key}"])            



