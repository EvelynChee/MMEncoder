import collections
import copy
import logging
import os
import pickle
from scipy.spatial.distance import cdist

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, precision_score

from inclearn.lib import factory, herding, losses, network, schedulers, utils
from inclearn.lib.network import hook
from inclearn.models.base import IncrementalLearner

EPSILON = 1e-8

logger = logging.getLogger(__name__)


class iCaRL(IncrementalLearner):
    def __init__(self, args):
        super().__init__()
        self._n_classes = args['n_classes']
        self._n_classes_per_task = args['n_classes_per_task']
        self._n_tasks = args['n_tasks']

        self._nlabel = args["nlabel"]
        self._disable_progressbar = args.get("no_progressbar", False)

        self._device = args["device"][0]
        self._multiple_devices = args["device"]

        self._opt_name = args["optimizer"]
        self._lr = args["lr"]
        self._weight_decay = args["weight_decay"]
        self._n_epochs = args["epochs"]

        self._scheduling = args["scheduling"]
        self._lr_decay = args["lr_decay"]
        self._groupwise_factors = args.get("groupwise_factors", {})
        
        self._classification_loss = args.get("classification_loss", 'ce')

        self._setup_network(args)
        
        self._old_model = None
        
        self._class_means = None
        self._class_counts = None
        
    def _setup_network(self, args):
        self._network = network.FusionNet(
            args['dataset'],
            self._n_classes,
            modalities=args.get("modalities", None),
            device=self._device,
        )
            
    # ----------
    # Public API
    # ----------

    def _before_task(self):   
        self._network.new_task(self._seen_classes-self._old_seen_classes)
        
        if self._groupwise_factors:
            params = []
            for group_name, group_params in self._network.get_group_parameters().items():
                factor = self._groupwise_factors.get(group_name, 1.0)
                if isinstance(factor, list):
                    factor = factor[0] if self._task == 0 else factor[1]
                if factor == 0.:
                    continue
                params.append({"params": group_params, "lr": self._lr * factor})
                logger.info(f"Group: {group_name}, lr: {self._lr * factor}.")
        else:
            params = []
            for group_name, group_params in self._network.get_group_parameters().items():
                params.append({"params": group_params, "lr": self._lr})
                logger.info(f"Group: {group_name}, lr: {self._lr}.")

        self._optimizer = factory.get_optimizer(
            params, self._opt_name, self._lr, self._weight_decay
        )

        self._scheduler = factory.get_lr_scheduler(
            self._scheduling,
            self._optimizer,
            nb_epochs=self._n_epochs,
            lr_decay=self._lr_decay,
            task=self._task
        )
            
    def _train_task(self, train_loader, test_train_loader):
        logger.debug("nb {}.".format(len(train_loader.dataset)))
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
                inputs = input_dict

                self._optimizer.zero_grad()
                loss = self._forward_loss(
                    training_network,
                    inputs,
                    targets,
                    task_id,
                    **kwargs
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

    def _print_metrics(self, prog_bar, epoch, nb_epochs, nb_batches):
        pretty_metrics = ", ".join(
            "{}: {}".format(metric_name, round(metric_value / nb_batches, 3))
            for metric_name, metric_value in self._metrics.items()
        )

        if prog_bar is None:
            logger.info(
                "T{}/{}, E{}/{} => {}".format(
                    self._task + 1, self._n_tasks, epoch + 1, nb_epochs, pretty_metrics
                )
            )
        else:
            prog_bar.set_description(
                "T{}/{}, E{}/{} => {}".format(
                    self._task + 1, self._n_tasks, epoch + 1, nb_epochs, pretty_metrics
                )
            )

    def _forward_loss(
        self,
        training_network,
        inputs,
        targets,
        task_id,
        **kwargs
    ):
        
        inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in inputs.items()} 
        targets = targets.to(self._device)
        
        outputs = training_network(inputs)

        loss = self._compute_loss(inputs, outputs, targets, task_id, **kwargs)            
        if bool(torch.isnan(loss).item()): #not utils.check_loss(loss):
            raise ValueError("A loss is NaN: {}".format(self._metrics))

        self._metrics["loss"] += loss.item()    
        if self._classification_loss == 'ce':
            self._metrics["acc"] += (targets == outputs['logits'].argmax(axis=1)).float().mean().item()

        return loss                    

    def _after_task(self):
        self._old_model = self._network.copy().freeze().to(self._device)
        self._network.on_task_end()
        
    def _after_task_intensive(self, inc_dataset, train_loader, test_train_loader):
        targets = []
        features = []        
        with torch.no_grad():
            for input_dict in test_train_loader:
                targets.append(input_dict.pop("target").numpy())
                input_dict.pop("task_id").numpy()

                inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items()}                 
                features.append(self._network(inputs)['features_fused'].detach().cpu().numpy())        
        inc_dataset.update_exemplar_by_herding(np.concatenate(features), np.concatenate(targets))
        
        self._class_means = self.compute_examplar_mean(inc_dataset)
        
        if self._classification_loss == 'bce':
            train_ypreds, train_ytrue, train_zid = self._eval_task(train_loader, predict_class=False)
            
            logger.info(f"Distance range: {np.min(train_ypreds)}, {np.max(train_ypreds)}")
            thresholds = np.linspace(np.min(train_ypreds), np.max(train_ypreds), 201)[1:-1]
            _f1s = []
            for t in thresholds:
                _preds = copy.deepcopy(train_ypreds)
                _preds[_preds > t] = 1
                _preds[_preds <= t] = 0

                _f1s.append(f1_score(train_ytrue, _preds, average=None))

            _f1s = np.array(_f1s)
#             best_threshold = (np.argmax(_f1s, axis=0) + 1) * 0.005
            best_threshold = thresholds[np.argmax(_f1s, axis=0)]
            logger.info(f"Class thresholds: {list(best_threshold)}.")
            self.cls_thresholds = best_threshold
                
    def _eval_task(self, data_loader, predict_class=True):
        ypred = []
        ytrue = []
        zid = []

        for input_dict in data_loader:
            targets = input_dict.pop("target").numpy()
            task_id = input_dict.pop("task_id").numpy()

            inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in input_dict.items()} 
            features = self._network(inputs)['features_fused'].detach().cpu().numpy()
            features = (features.T / (np.linalg.norm(features.T, axis=0) + EPSILON)).T
            sqd = cdist(self._class_means, features, 'sqeuclidean')        
            preds = (-sqd).T
            
            if self._classification_loss == 'bce':
                if predict_class:
                    for i in range(self._n_classes):
                        pred = preds[:, i]
                        pred[pred > self.cls_thresholds[i]] = 1
                        pred[pred <= self.cls_thresholds[i]] = 0
                        preds[:, i] = pred
            else:
                if predict_class:
                    preds = np.argmax(preds, axis=1)                    

            ypred.append(preds)
            ytrue.append(targets)
            zid.append(task_id)            

        ypred = np.concatenate(ypred)
        ytrue = np.concatenate(ytrue)
        zid = np.concatenate(zid)
        
        return ypred, ytrue, zid
        

    def compute_examplar_mean(self, inc_dataset):
        loader = inc_dataset.get_cur_exemplar_loader()
        
        targets, features = [], []

        for input_dict in loader:
            _targets = input_dict.pop("target")
            task_id = input_dict.pop("task_id")
            inputs = input_dict
            inputs = {key: {key2: value2.to(self._device) for key2, value2 in value.items()} if isinstance(value, dict) else value.to(self._device) for key, value in inputs.items()} 

            _targets = _targets.numpy()
            _features = self._network(inputs)['features_fused'].detach().cpu().numpy()

            features.append(_features)
            targets.append(_targets)

        features = np.concatenate(features)
        targets = np.concatenate(targets)
        
        class_means = np.full((self._seen_classes, 1024), np.inf)
        for class_idx in range(self._seen_classes):
            if self._classification_loss == 'bce':
                class_features = features[targets[:,class_idx] == 1]
            else:
                class_features = features[targets == class_idx]
            class_features = (class_features.T / (np.linalg.norm(class_features.T, axis=0) + EPSILON)).T
            class_mean = np.mean(class_features, axis=0)
            class_mean /= (np.linalg.norm(class_mean) + EPSILON)
            class_means[class_idx] = class_mean

        return class_means


    # -----------
    # Private API
    # -----------

    def _compute_loss(self, inputs, outputs, targets, task_id):     
        if self._old_model is None:
            if self._classification_loss == 'bce':
                loss = F.binary_cross_entropy_with_logits(outputs["logits"][:,:self._seen_classes], targets[:,:self._seen_classes])      
            elif self._classification_loss == 'ce':
                loss = F.cross_entropy(outputs["logits"][:,:self._seen_classes], targets)      
            else:
                raise NotImplementedError("Unknwon classification loss type {}.".format(self._classification_loss))
        else:
            
            with torch.no_grad():
                old_targets = self._old_model(inputs)["logits"][:,:self._old_seen_classes].detach()

            if self._classification_loss == 'ce':
                onehot_targets = utils.to_onehot(targets, self._seen_classes).to(self._device)
                loss = F.cross_entropy(outputs["logits"][:,:self._seen_classes], onehot_targets) + \
                    F.binary_cross_entropy_with_logits(outputs["logits"][:,:self._old_seen_classes], torch.sigmoid(old_targets)) 
                
            elif self._classification_loss == 'bce':
                new_targets = targets[:,:self._seen_classes].clone()
                new_targets[..., :self._old_seen_classes] = torch.sigmoid(old_targets)                
                loss = F.binary_cross_entropy_with_logits(outputs["logits"][:,:self._seen_classes], new_targets)                
            else:
                raise ValueError(
                    "Unknown classification loss selection {}.".format(self._clf_loss['type'])
                )    
            
        return loss
