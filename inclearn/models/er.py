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


class ER(Finetune):
    def __init__(self, args):
        super().__init__(args)
               
    def _after_task_intensive(self, inc_dataset, train_loader, test_train_loader):
        inc_dataset.update_exemplar()
        super()._after_task_intensive(inc_dataset, train_loader, test_train_loader)        

