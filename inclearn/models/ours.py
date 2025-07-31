import collections
import copy
import logging
import os
import pickle

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from inclearn.lib import factory, herding, losses, network, schedulers, utils
from inclearn.lib.network import hook
from inclearn.models.finetune import Finetune

EPSILON = 1e-8

logger = logging.getLogger(__name__)


class Ours(Finetune):
    def __init__(self, args):
        super().__init__(args)        
        self.cls_thresholds = []
        
        self._gating_config = args.get('gating_config', {'lr': self._lr, 'epochs': 10})
        self._align_loss = args.get("align_loss", {'lambda': 1.0})
        self._preserve_loss = args.get("preserve_loss", {'lambda': 1.0})
        self._distil_loss = args.get("distil_loss", {'lambda': 1.0})
        
    def _setup_network(self, args):
        self._network = network.MMNet(
            args['dataset'],
            self._n_classes,
            modalities=args.get("modalities", None),
            device=self._device,
            n_experts=args.get("n_experts", 10),
        )
                    
    # ----------
    # Public API
    # ----------
    def _train_task(self, train_loader, test_train_loader):
        logger.info("Training model...")        
        self._training_step(train_loader, 0, self._n_epochs)

    def _training_step(
        self, train_loader, initial_epoch, nb_epochs, record_bn=True, clipper=None, **kwargs
    ):
        best_epoch, best_acc = -1, -1.
        wait = 0

        if len(self._multiple_devices) > 1:
            logger.info("Duplicating model on {} gpus.".format(len(self._multiple_devices)))
            training_network = nn.DataParallel(self._network, self._multiple_devices)
        else:
            training_network = self._network

        for epoch in range(initial_epoch, nb_epochs):
            self._metrics = collections.defaultdict(float)

            self._epoch_percent = epoch / (nb_epochs - initial_epoch)

            prog_bar = tqdm(
                train_loader,
                disable=self._disable_progressbar,
                ascii=True,
                bar_format="{desc}: {percentage:3.0f}% | {n_fmt}/{total_fmt} | {rate_fmt}{postfix}"
            )
            for i, input_dict in enumerate(prog_bar, start=1):
                targets = input_dict.pop("target")
                task_id = input_dict.pop("task_id")
                past_logits = input_dict.pop("past_logits") if 'past_logits' in input_dict else None
                inputs = input_dict

                self._optimizer.zero_grad()
                loss = self._forward_loss(
                    training_network,
                    inputs,
                    targets,
                    task_id,
                    past_logits=past_logits,
                )
                loss.backward()
                self._optimizer.step()

                if clipper:
                    training_network.apply(clipper)
                    
                self._print_metrics(prog_bar, epoch, nb_epochs, i)
                
            if self._disable_progressbar:
                self._print_metrics(None, epoch, nb_epochs, i)

            if self._scheduler:
                self._scheduler.step()
                
    def _freeze_adapter(self, data_loader):
        self._network.eval()
        self._network.encoders.reset_counter()
        with torch.no_grad():
            for input_dict in data_loader:
                input_dict.pop("target")
                input_dict.pop("task_id")
                inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items()} 
                self._network(inputs, testing=True, record_count=True)
        
        for layer in range(self._network.encoders.layers):
            print(self._network.encoders.choosen_count_list[layer])
        
        self._network.freeze_adapter()        
        
    def _forward_loss(
        self,
        training_network,
        inputs,
        targets,
        task_id,
        past_logits,
#         **kwargs
    ):
        
        inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in inputs.items()} 
        targets = targets.to(self._device)

        outputs = training_network(inputs)

        loss = self._compute_loss(inputs, outputs, targets, task_id, past_logits)   
                            
        if bool(torch.isnan(loss).item()): 
            raise ValueError("A loss is NaN: {}".format(self._metrics))

        self._metrics["loss"] += loss.item()  
        if self._classification_loss == 'ce' :
            self._metrics["acc"] += (targets == outputs['logits'].argmax(axis=1)).float().mean().item()

        return loss  


    def _compute_loss(self, inputs, outputs, targets, task_id, past_logits):     
        if self._classification_loss == 'bce':
            loss = F.binary_cross_entropy_with_logits(outputs["logits"], targets)      
        elif self._classification_loss == 'ce':
            loss = F.cross_entropy(outputs["logits"], targets)      
        else:
            raise NotImplementedError("Unknown classification loss type {}.".format(self._classification_loss))

        self._metrics['clf_loss'] += loss.item()

        if self._task > 0 and self._distil_loss['lambda'] > 0:
            past_idx = task_id != self._task
            ldistil_loss = self._distil_loss['lambda'] * np.sqrt(self._task) * F.mse_loss(past_logits[past_idx, :self._n_classes].to(self._device), outputs['logits'][past_idx])            
            self._metrics['ldis_loss'] += ldistil_loss.item() 
            loss += ldistil_loss
            
        if self._align_loss['lambda'] > 0:
            fused_proj = []
            
            loss_align = 0
            for modality in self._network.modalities:
                fused_proj = torch.stack([outputs[f"features_{modality}"], outputs[f"features_fused"]], dim=1)
                fused_proj = F.normalize(fused_proj, dim=-1)
                if self._classification_loss == 'ce':
                    loss_align += losses.sup_con_current(fused_proj, task_id==self._task, labels=targets, contrast_mode='one', 
                                                                 temperature=self._align_loss['temperature'], base_temperature=self._align_loss['temperature'])
                elif self._classification_loss == 'bce':
                    loss_align += losses.multi_sup_con_current(fused_proj, task_id==self._task, labels=targets, contrast_mode='one', 
                                                                 temperature=self._align_loss['temperature'], base_temperature=self._align_loss['temperature'])

            loss_align /= len(self._network.modalities)
            loss_align *= self._align_loss['lambda']
            self._metrics["align_loss"] += loss_align.item()   
            loss += loss_align

        if self._task > 0 and self._preserve_loss['lambda'] > 0:
            past_idx = task_id != self._task
            mask = torch.scatter(
                torch.ones(past_idx.sum(), past_idx.sum()),
                1,
                torch.arange(past_idx.sum()).view(-1, 1),
                0
            ).to(self._device)

            past_fused = F.normalize(past_logits[past_idx, self._n_classes:].to(self._device), dim=1)
            past_fused_sim = torch.div(torch.matmul(past_fused, past_fused.T), self._preserve_loss['temperature'])[mask.bool()].view(past_idx.sum(), -1)

            cur_fused = F.normalize(outputs[f"features_fused"][past_idx], dim=1)
            cur_fused_sim = torch.div(torch.matmul(cur_fused, cur_fused.T), self._preserve_loss['temperature'])[mask.bool()].view(past_idx.sum(), -1)

            loss_preserve = F.kl_div(F.log_softmax(cur_fused_sim, dim=1), F.softmax(past_fused_sim, dim=1).detach(), reduction='batchmean')
            loss_preserve *= self._preserve_loss['lambda'] * np.sqrt(self._task) 

            self._metrics["preserve_loss"] += loss_preserve.item()
            loss += loss_preserve
        
        return loss
    
    def _update(self, test_train_loader):
        self._network.encoders.reset_counter()
        with torch.no_grad():
            ypred_train = []
            ytrue_train = []
            for input_dict in test_train_loader:
                targets = input_dict.pop("target").numpy()
                ytrue_train.append(targets)
                
                inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items() if key!="task_id"}            
                outputs = self._network(inputs, testing=True, record_count=True)
                features = torch.cat([outputs['logits'],outputs['features_fused']], dim=1).detach().cpu().numpy()          
                del outputs
                ypred_train.append(features)
        ypred_train = np.concatenate(ypred_train)
        ytrue_train = np.concatenate(ytrue_train)
        self.inc_dataset.update_cur_train_predictions(ypred_train)
        
        for layer in range(self._network.encoders.layers):
            print(self._network.encoders.choosen_count_list[layer])        
        self._network.freeze_adapter()    
        
        if self._task > 0:
            with torch.no_grad():
                ypred = []
                ytrue = []
                for input_dict in self.inc_dataset.get_cur_exemplar_loader(drop_last=False, shuffle=False):
                    targets = input_dict.pop("target").numpy()
                    ytrue.append(targets)

                    inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items() if key!="task_id"}            
                    outputs = self._network(inputs, testing=True, record_count=False)
                    features = torch.cat([outputs['logits'],outputs['features_fused']], dim=1).detach().cpu().numpy()          
                    del outputs
                    ypred.append(features)
            ypred = np.concatenate(ypred)
            self.inc_dataset.update_exemplar_predictions(ypred)
        
        self.inc_dataset.update_exemplar()
    
        return ytrue_train, ypred_train
        
    def _after_task_intensive(self, inc_dataset, train_loader, test_train_loader):
        ytrue, ypred = self._update(test_train_loader)
            
        if self._classification_loss == 'bce':
            ypred_sigmoid = 1/(1 + np.exp(-ypred[:,:self._n_classes])) 
            
            thresholds = np.arange(0.005, 1, 0.005)
            _f1s = []
            for t in thresholds:
                _preds = copy.deepcopy(ypred_sigmoid)
                _preds[_preds > t] = 1
                _preds[_preds <= t] = 0

                _f1s.append(f1_score(ytrue, _preds, average=None))

            _f1s = np.array(_f1s)

            self.cls_thresholds = (np.argmax(_f1s, axis=0) + 1) * 0.005
            logger.info(f"Class thresholds: {list(self.cls_thresholds)}.")

        
    def _eval_task(self, data_loader, predict_class=True, use_gating=True):
        ypred = []
        ytrue = []
        zid = []
        
        with torch.no_grad():
            for input_dict in data_loader:
                targets = input_dict.pop("target").numpy()
                task_id = input_dict.pop("task_id").numpy()

                ytrue.append(targets)
                zid.append(task_id)

                inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items()} 
                outputs = self._network(inputs, testing=True)
                logits = outputs["logits"].detach()
                
                if self._classification_loss == 'bce':
                    preds = F.sigmoid(logits).cpu().numpy()

                    if predict_class:
                        for i in range(self._n_classes):
                            pred = preds[:, i]
                            pred[pred > self.cls_thresholds[i]] = 1
                            pred[pred <= self.cls_thresholds[i]] = 0
                            preds[:, i] = pred
                
                else:
                    preds = F.softmax(logits, dim=1).cpu().numpy()

                    if predict_class:
                        preds = np.argmax(preds, axis=1)             

                ypred.append(preds)

        ypred = np.concatenate(ypred)
        ytrue = np.concatenate(ytrue)
        zid = np.concatenate(zid)
        
        
        return ypred, ytrue, zid



