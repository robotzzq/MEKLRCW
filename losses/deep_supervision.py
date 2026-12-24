import torch.nn as nn


class DeepSupervisionWrapper(nn.Module):
    def __init__(self, loss, weights=None):
        """Deep Supervision Wrapper"""
        super().__init__()
        self.weights = weights
        self.loss = loss

    def forward(self, x, y):
        deep_supervision_loss = 0
        if self.weights is None:
            self.weights = [1 / len(x)] * len(x)
        for i in range(len(x)):
            if x[i] is not None:
                if isinstance(y, list):
                    deep_supervision_loss += self.weights[i] * self.loss(x[i], y[i])
                else:
                    deep_supervision_loss += self.weights[i] * self.loss(x[i], y)
        return deep_supervision_loss
