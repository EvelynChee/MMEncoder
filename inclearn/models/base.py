import abc
import logging
import os
# from collections import OrderedDict
import torch

LOGGER = logging.Logger("IncLearn", level="INFO")

logger = logging.getLogger(__name__)


class IncrementalLearner(abc.ABC):
    """Base incremental learner.

    Methods are called in this order (& repeated for each new task):

    1. set_task_info
    2. before_task
    3. train_task
    4. after_task
    5. eval_task
    """

    def __init__(self, *args, **kwargs):
        self._network = None
        self._seen_classes = 0

    def set_task_info(self, task_info):
        self._task = task_info["task"]
        self._old_seen_classes = self._seen_classes
        self._cur_task_classes = task_info['max_class']
        self._seen_classes = max(self._seen_classes, self._cur_task_classes)
        logger.info(f"Current number of seen classes: {self._seen_classes}")

    def before_task(self):
        LOGGER.info("Before task")
        self.eval()
        return self._before_task()

    def train_task(self, train_loader, test_train_loader):
        LOGGER.info("train task")
        self.train()
        self._train_task(train_loader, test_train_loader)

    def after_task_intensive(self, inc_dataset, train_loader, test_train_loader):
        LOGGER.info("after task")
        self.eval()
        self._after_task_intensive(inc_dataset, train_loader, test_train_loader)

    def after_task(self):
        LOGGER.info("after task")
        self.eval()
        self._after_task()
        torch.cuda.empty_cache()        

    def eval_task(self, data_loader):
        LOGGER.info("eval task")
        self.eval()
        return self._eval_task(data_loader)

    def get_memory(self):
        return None

    def get_val_memory(self):
        return None

    def _before_task(self):
        pass

    def _train_task(self, train_loader, test_train_loader):
        raise NotImplementedError

    def _after_task_intensive(self, inc_dataset, train_loader, test_train_loader):
        pass

    def _after_task(self):
        pass

    def _eval_task(self, data_loader):
        raise NotImplementedError

    def save_metadata(self, directory, run_id):
        pass

    def load_metadata(self, directory, run_id):
        pass

    @property
    def _new_task_index(self):
        return self._task * self._task_size

    @property
    def inc_dataset(self):
        return self.__inc_dataset

    @inc_dataset.setter
    def inc_dataset(self, inc_dataset):
        self.__inc_dataset = inc_dataset

    @property
    def network(self):
        return self._network

    def save_parameters(self, directory, run_id):
        path = os.path.join(directory, f"net_{run_id}_task_{self._task}.pth")
        logger.info(f"Saving model at {path}.")
        self.network.save(path)

    def load_parameters(self, directory, run_id):
        path = os.path.join(directory, f"net_{run_id}_task_{self._task}.pth")
        if not os.path.exists(path):
            return
        
        logger.info(f"Loading model at {path}.")
        try:
            self.network.load(path)
        except Exception:
            raise ValueError("Cannot load weights")


    def eval(self):
        self._network.eval()

    def train(self):
        self._network.train()
