from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score


def prepare_targets(labels: torch.Tensor, task: str) -> torch.Tensor:
    if task == "multi-label, binary-class":
        return labels.float()
    return labels.view(-1).long()


def build_criterion(task: str) -> nn.Module:
    if task == "multi-label, binary-class":
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


def logits_to_probabilities(logits: torch.Tensor, task: str) -> torch.Tensor:
    if task == "multi-label, binary-class":
        return torch.sigmoid(logits)
    return F.softmax(logits, dim=1)


def compute_classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    task: str,
) -> Dict[str, float]:
    probs = logits_to_probabilities(logits, task).detach().cpu().numpy()

    if task == "multi-label, binary-class":
        y_true = targets.detach().cpu().numpy()
        y_pred = (probs >= 0.5).astype(np.float32)
        acc = float((y_pred == y_true).mean() * 100.0)
        try:
            auc = float(roc_auc_score(y_true, probs, average="macro"))
        except ValueError:
            auc = 0.0
        return {"acc": acc, "auc": auc}

    y_true = targets.detach().cpu().numpy().reshape(-1)
    y_pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    try:
        if probs.shape[1] == 2:
            auc = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = 0.0
    return {"acc": acc, "auc": auc}
