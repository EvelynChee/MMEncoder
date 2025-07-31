import collections
import copy
import logging
import os
import pickle

import numpy as np
import torch
import scipy
import scipy.linalg
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from torch.optim import SGD, Adam

from inclearn.lib import factory, herding, losses, network, schedulers, utils
from inclearn.models.finetune import Finetune

EPSILON = 1e-8

logger = logging.getLogger(__name__)


class GDumb(Finetune):
    def __init__(self, args):
        super().__init__(args)
               
        self.args = args
        
    def _before_task(self):   
        self._network = network.FusionNet(
            self.args['dataset'],
            self._seen_classes,
            modalities=self.args.get("modalities", None),
            device=self._device,
        )
        self.inc_dataset.update_exemplar()
        super()._before_task()        
    
    def _train_task(self, train_loader, test_train_loader):
        loader = self.inc_dataset.get_cur_exemplar_loader(shuffle=True)        
        logger.info("nb {}.".format(sum([len(dataset) for dataset in loader.dataset.datasets])))
        self._training_step(loader, 0, self._n_epochs)
        

