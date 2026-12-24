# from losses.dice import DICELoss, DiceCELoss
from monai.losses import DiceCELoss, DiceLoss
from torch.nn import CrossEntropyLoss, MSELoss

from losses.ncc import NCCLoss
from losses.register import RegisterLoss
from losses.regularization import SpatialRegularizationLoss


def get_loss(loss_type, **kwargs):
    """
    Factory function to create a network based on the name provided.
    """
    if loss_type == "CELoss":
        loss = CrossEntropyLoss(**kwargs)
    elif loss_type == "DiceLoss":
        loss = DiceLoss(**kwargs)
    elif loss_type == "DiceCELoss":
        loss = DiceCELoss(**kwargs)
    elif loss_type == "MSELoss":
        loss = MSELoss(**kwargs)
    elif loss_type == "NCCLoss":
        loss = NCCLoss(**kwargs)
    elif loss_type == "RegisterLoss":
        loss = RegisterLoss(**kwargs)
    elif loss_type == "SpatialRegularLoss":
        loss = SpatialRegularizationLoss(**kwargs)
    else:
        raise ValueError(f"Loss {loss_type} is not supported.")

    return loss
