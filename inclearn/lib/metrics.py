import collections

import numpy as np
import torch

from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

# +
class MetricLogger:

    def __init__(self, nb_tasks, nb_classes):
        self.metrics = collections.defaultdict(list)

        self.nb_tasks = nb_tasks
        self.nb_classes = nb_classes

        self._task_counter = 0

    def log_task(self, ypreds, ytrue, zid):
        self.metrics["f1"].append(
            f1_per_task(ypreds, ytrue, zid, self.nb_tasks)            
        )  
            
        self.metrics["accuracy"].append(
            accuracy_per_task(ypreds, ytrue, zid, self.nb_tasks, topk=1)
        )  
        
        self.metrics["incremental_accuracy"].append(incremental(self.metrics["accuracy"]))

        self.metrics["incremental_f1"].append(incremental(self.metrics["f1"]))
        
        self.metrics["forgetting"].append(forgetting(self.metrics["f1"]))
        self.metrics["incremental_forgetting"].append(np.mean(self.metrics["forgetting"]))

        if self._task_counter > 0:
            self.metrics["old_accuracy"].append(old_accuracy(ypreds, ytrue, zid, self._task_counter))
            self.metrics["new_accuracy"].append(new_accuracy(ypreds, ytrue, zid, self._task_counter))
            self.metrics["old_f1"].append(old_f1(ypreds, ytrue, zid, self._task_counter))
            self.metrics["new_f1"].append(new_f1(ypreds, ytrue, zid, self._task_counter))

        self._task_counter += 1

    @property
    def last_results(self):
        results = {
            "task_id": len(self.metrics["accuracy"]) - 1,
            "accuracy": self.metrics["accuracy"][-1],
            "f1": self.metrics["f1"][-1],
            "incremental_accuracy": self.metrics["incremental_accuracy"][-1],
            "incremental_f1": self.metrics["incremental_f1"][-1],
            "forgetting": self.metrics["forgetting"][-1],
            "incremental_forgetting": self.metrics["incremental_forgetting"][-1],
        }
        
        if "old_accuracy" in self.metrics:
            results.update(
                {
                    "old_accuracy": self.metrics["old_accuracy"][-1],
                    "new_accuracy": self.metrics["new_accuracy"][-1],
                    "old_f1": self.metrics["old_f1"][-1],
                    "new_f1": self.metrics["new_f1"][-1],
                    "avg_old_accuracy": np.mean(self.metrics["old_accuracy"]),
                    "avg_new_accuracy": np.mean(self.metrics["new_accuracy"]),
                    "avg_old_f1": np.mean(self.metrics["old_f1"]),
                    "avg_new_f1": np.mean(self.metrics["new_f1"]),
                }
            )
        
        if "md_f1" in self.metrics:
            results.update({"md_f1": self.metrics["md_f1"][-1]})            

        return results


# -

def f1_per_task(ypreds, ytrue, zid, cur_task):
    all_f1 = {}

    all_f1["total"] = f1_score(ytrue, ypreds, average='weighted')

    for task in range(cur_task+1):
        idxes = np.where(zid==task)[0]
        if len(idxes) > 0:
            all_f1[f"Task{task}"] = f1_score(ytrue[idxes], ypreds[idxes], average='weighted')

    return all_f1

def accuracy_per_task(ypreds, ytrue, zid, cur_task, topk=1):
    """Computes accuracy for the whole test & per task.

    :param ypred: The predictions array.
    :param ytrue: The ground-truth array.
    :param zid: The task ID array.
    :return: A dictionnary.
    """
    all_acc = {}

    all_acc["total"] = accuracy_score(ytrue.reshape(-1), ypreds.reshape(-1)) 

    for task in range(cur_task+1):
        idxes = np.where(zid==task)[0]
        if len(idxes) > 0:
            all_acc[f"Task{task}"] = accuracy_score(ytrue[idxes].reshape(-1), ypreds[idxes].reshape(-1)) 

    return all_acc

def old_f1(ypreds, ytrue, zid, cur_task):
    """Computes accuracy for the whole test & per task.

    :param ypred: The predictions array.
    :param ytrue: The ground-truth array.
    :param zid: The task ID array.
    :return: A dictionnary.
    """
    old_task_indexes = np.where(zid < cur_task)[0]
    return f1_score(ytrue[old_task_indexes], ypreds[old_task_indexes], average='weighted')


def old_accuracy(ypreds, ytrue, zid, cur_task):
    """Computes accuracy for the whole test & per task.

    :param ypred: The predictions array.
    :param ytrue: The ground-truth array.
    :param zid: The task ID array.
    :return: A dictionnary.
    """
    old_task_indexes = np.where(zid < cur_task)[0]
    return accuracy_score(ytrue[old_task_indexes].reshape(-1), ypreds[old_task_indexes].reshape(-1)) 


def new_f1(ypreds, ytrue, zid, cur_task):
    """Computes accuracy for the whole test & per task.

    :param ypred: The predictions array.
    :param ytrue: The ground-truth array.
    :param zid: The task ID array.
    :return: A dictionnary.
    """
    new_task_indexes = np.where(zid == cur_task)[0]
    return f1_score(ytrue[new_task_indexes], ypreds[new_task_indexes], average='weighted')


def new_accuracy(ypreds, ytrue, zid, cur_task):
    """Computes accuracy for the whole test & per task.

    :param ypred: The predictions array.
    :param ytrue: The ground-truth array.
    :param zid: The task ID array.
    :return: A dictionnary.
    """
    new_task_indexes = np.where(zid == cur_task)[0]
    return accuracy_score(ytrue[new_task_indexes].reshape(-1), ypreds[new_task_indexes].reshape(-1)) 


def incremental(accuracies):
    """Computes the average incremental accuracy as described in iCaRL.

    It is the average of the current task accuracy (tested on 0-X) with the
    previous task accuracy.

    :param acc_dict: A list TODO
    """
    return sum(task_acc["total"] for task_acc in accuracies) / len(accuracies)


def forgetting(accuracies):
    if len(accuracies) == 1:
        return 0.

    last_accuracies = accuracies[-1]
    usable_tasks = last_accuracies.keys()

    forgetting = 0.
    for task in range(len(accuracies)-1):

        max_task = 0.
        for task_accuracies in accuracies[:-1]:
            if f"Task{task}" in task_accuracies:
                max_task = max(max_task, task_accuracies[f"Task{task}"])

        forgetting += max_task - last_accuracies[f"Task{task}"]

    return forgetting / (len(accuracies)-1)   # average across t-1 tasks


def forward_transfer(accuracies):
    """Measures the influence that learning a task has on the performance of future tasks.

    References:
        * Don't forget, there is more than forgetting: new metrics for Continual Learning
          Diaz et al.
          NeurIPS Workshop 2018
    """
    nb_tasks = len(accuracies)

    fwt = 0
    for i in range(nb_tasks):
        pass
