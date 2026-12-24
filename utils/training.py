import torch
import torch.optim as optim


def build_optimizer(opt, model):
    """Build optimizer."""
    if opt["type"] == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=opt["lr"],
            betas=opt["betas"],
            eps=opt["eps"],
            weight_decay=opt["wd"],
            amsgrad=opt["amsgrad"],
        )
    elif opt["type"] == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=opt["lr"],
            momentum=opt["mom"],
            weight_decay=opt["wd"],
            dampening=opt["damp"],
            nesterov=opt["nesterov"],
        )
    else:
        raise Exception(f"No such optimizer: {opt}!")
    return optimizer


def adjust_lr(opt, optimizer, epoch):
    """Adjust learning rate."""
    lr = opt["lr"]
    if epoch >= opt["lr-steps"][0]:
        lr *= opt["lr-factor"]
    if epoch >= opt["lr-steps"][1]:
        lr *= opt["lr-factor"]
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


class LambdaStepLR(optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, lr_lambda, last_step=-1):
        super().__init__(optimizer, lr_lambda, last_step)

    @property
    def last_step(self):
        """Use last_epoch for the step counter"""
        return self.last_epoch

    @last_step.setter
    def last_step(self, v):
        self.last_epoch = v


class PolyLR(LambdaStepLR):
    """DeepLab learning rate policy"""

    def __init__(self, optimizer, max_iter, power=0.9, last_step=-1):
        super().__init__(
            optimizer, lambda s: (1 - s / (max_iter + 1)) ** power, last_step
        )


def save_checkpoint(
    prefix, model, optimizer, lr_scheduler, current, best=None, key_metric=None
):
    """Save checkpoint."""
    is_best = False
    if (best is not None) and (key_metric is not None):
        if current["val"][key_metric] < best["val"][key_metric]:
            best["epoch"] = current["epoch"]
            best["train"] = current["train"]
            best["val"] = current["val"]
            is_best = True

    checkpoint = {
        "best": best,
        "current": current,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": lr_scheduler.state_dict(),
    }
    torch.save(checkpoint, f"{prefix}-{current['epoch']:04d}.ckpt")

    if is_best:
        torch.save(checkpoint, f"{prefix}-best.ckpt")


def optimizer_to(optimizer, device):
    """Optimizer device."""

    for param in optimizer.state.values():
        # Not sure there are any global tensors in the state dict
        if isinstance(param, torch.Tensor):
            param.data = param.data.to(device)
            if param._grad is not None:
                param._grad.data = param._grad.data.to(device)
        elif isinstance(param, dict):
            for subparam in param.values():
                if isinstance(subparam, torch.Tensor):
                    subparam.data = subparam.data.to(device)
                    if subparam._grad is not None:
                        subparam._grad.data = subparam._grad.data.to(device)


def log_grad_norm(module, grad_input, grad_output):
    """Log gradient norm hook."""
    if grad_output[0] is not None:
        norm = grad_output[0].norm().item()
        print(f"Layer {module.__class__.__name__}: {norm}")
