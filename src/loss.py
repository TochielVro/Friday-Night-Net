import torch


def binary_focal_loss(y, pred, gamma, pos_weight, eps=1e-7):
    """
    Binary focal loss for when y=1 is the minority class.
    Clamped to [eps, 1 - eps] to prevent NaN from log(0) on CUDA.
    """
    pred_safe = torch.clamp(pred, min=eps, max=1.0 - eps)
    return -(y * (1.0 - pred_safe).pow(gamma) * pred_safe.log() +
             pos_weight * (1.0 - y) * pred_safe.pow(gamma) * (1.0 - pred_safe).log()).mean()


def multi_focal_loss(y, pred, gamma, pos_weight, eps=1e-7):
    """
    Multi-class focal loss for when y=0 is the majority class.
    Clamped to [eps, 1 - eps] to prevent NaN from log(0) on CUDA.
    """
    p_y = pred[torch.arange(len(pred), device=pred.device), y]
    p_y_safe = torch.clamp(p_y, min=eps, max=1.0 - eps)
    weight_mask = torch.where(y == 0, pos_weight, 1.0)
    return -(weight_mask * (1.0 - p_y_safe).pow(gamma) * p_y_safe.log()).mean()
