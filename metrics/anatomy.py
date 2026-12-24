import numpy as np
import torch
import torch.nn.functional as nnf
from scipy.ndimage import morphology
from scipy.spatial import cKDTree


def onehot_np(labels, num_classes):
    labels_onehot = np.eye(num_classes + 1)[labels]
    labels_onehot = np.moveaxis(labels_onehot, source=-1, destination=0)
    return labels_onehot


def onehot_torch(labels, num_classes):
    labels_onehot = nnf.one_hot(labels, num_classes=(num_classes + 1))
    labels_onehot = torch.moveaxis(labels_onehot, source=-1, destination=1)
    return labels_onehot


def compute_confusion_matrix(predicted, target):
    axis_to_sum = tuple(range(1, len(predicted.shape)))
    tp = np.sum(predicted * target, axis=axis_to_sum)
    fp = np.sum(predicted * (1 - target), axis=axis_to_sum)
    fn = np.sum((1 - predicted) * target, axis=axis_to_sum)
    tn = np.sum((1 - predicted) * (1 - target), axis=axis_to_sum)
    return tp, fp, fn, tn


def compute_dice(predicted, target, smoothing=1):
    tp, fp, fn, tn = compute_confusion_matrix(predicted, target)
    dice = (2 * tp + smoothing) / (2 * tp + fp + fn + smoothing)
    return dice


def compute_dice_fast_multiclass(predicted, target, label_list=None, eps=1e-12):
    """Compute Dice function between two input tensors for the labels given in label_list.
    It returns a tensor of shape [N] where N is the length of the given label_list. If label_list is
    None, the function assumes the input tesnors are 0/1 tensors and will compute the binary Dice
    (so the output is a scalar tensor). This function cannot be used for training as histogramdd is
    not differentiable. For training use sof_dice_loss."""

    labels_sorted = np.sort(label_list)
    label_edges = np.sort(np.concatenate((labels_sorted - 0.1, labels_sorted + 0.1)))
    bins = [label_edges, label_edges]

    x = target.flatten()
    y = predicted.flatten()
    sample = np.stack((x, y), axis=-1)

    hist, _ = np.histogramdd(sample, bins=bins)
    idx = np.arange(0, 2 * len(labels_sorted), 2)

    diag_elements = np.diag(hist)[idx]
    sum_pred = np.sum(hist, axis=0)[idx]
    sum_true = np.sum(hist, axis=1)[idx]

    dice_scores_sorted = 2.0 * diag_elements / (sum_pred + sum_true + eps)
    remap_idx = np.searchsorted(labels_sorted, label_list)
    return dice_scores_sorted[remap_idx].tolist()


def compute_dist_multiclass(predicted, target, spacing=None):
    if spacing is None:
        spacing = (1.0,) * predicted.ndim

    image_diagonal = np.sqrt(
        np.sum((np.array(predicted.shape) * np.array(spacing)) ** 2)
    )

    classes = np.unique(np.concatenate((predicted, target)))
    classes = classes[classes != 0]

    hd_list, hd95_list, assd_list = [], [], []
    for c in classes:
        predicted_mask = predicted == c
        target_mask = target == c

        has_predicted = np.any(predicted_mask)
        has_target = np.any(target_mask)

        if not has_predicted and not has_target:
            hd_list.append(0.0)
            hd95_list.append(0.0)
            assd_list.append(0.0)
            continue

        if not has_predicted or not has_target:
            hd_list.append(image_diagonal)
            hd95_list.append(image_diagonal)
            assd_list.append(image_diagonal)
            continue

        predicted_border = predicted_mask ^ morphology.binary_erosion(
            predicted_mask, structure=np.ones([3] * predicted.ndim)
        )
        target_border = target_mask ^ morphology.binary_erosion(
            target_mask, structure=np.ones([3] * target.ndim)
        )

        predicted_border_coords = np.argwhere(predicted_border) * np.array(spacing)
        target_border_coords = np.argwhere(target_border) * np.array(spacing)

        tree_predicted = cKDTree(predicted_border_coords)
        tree_target = cKDTree(target_border_coords)

        d_target_to_predicted, _ = tree_predicted.query(target_border_coords, k=1)
        d_predicted_to_target, _ = tree_target.query(predicted_border_coords, k=1)

        hd = max(np.max(d_target_to_predicted), np.max(d_predicted_to_target))
        hd95 = max(
            np.percentile(d_target_to_predicted, 95),
            np.percentile(d_predicted_to_target, 95),
        )
        assd = (np.sum(d_target_to_predicted) + np.sum(d_predicted_to_target)) / (
            len(d_target_to_predicted) + len(d_predicted_to_target)
        )
        hd_list.append(hd.item())
        hd95_list.append(hd95.item())
        assd_list.append(assd.item())

    return hd_list, hd95_list, assd_list


class DiceMetric:
    """Dice Metric."""

    def __init__(self, label_dict):
        self.num_classes = len(label_dict)
        self.label_dict = label_dict
        self.dice_list = []
        self.res_dict = {}
        self.label_list = list(range(self.num_classes + 1))

    def reset(self):
        self.dice_list.clear()
        self.res_dict.clear()

    # def update(self, predicted_one_hot: np.ndarray, target_one_hot: np.ndarray) -> np.ndarray:
    #     dice = compute_dice(predicted_one_hot, target_one_hot)
    #     self.dice_list.append(dice.reshape(1, -1))

    def update(self, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
        dice = compute_dice_fast_multiclass(
            predicted, target, label_list=self.label_list
        )
        self.dice_list.append(np.array(dice).reshape(1, -1))

    def result(self):
        dices = np.concatenate(self.dice_list, axis=0)
        self.res_dict = {
            "Total-dsc": np.mean(np.mean(dices[:, 1:], axis=1), dtype=float)
        }  # Ignore background
        if self.label_dict is not None:
            for _k, _v in self.label_dict.items():
                self.res_dict[f"{_v}-dsc"] = np.mean(dices[:, int(_k)], dtype=float)

    def criteria(self):
        return {"criteria": self.res_dict["Total-dsc"]}
