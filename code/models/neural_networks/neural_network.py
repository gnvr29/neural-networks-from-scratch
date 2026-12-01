from abc import ABC, abstractmethod


class NeuralNetwork(ABC):
    """Base class for anything with a forward and a backward pass:
    a single layer, an activation, or a full model."""

    def __init__(self):
        self.training = True

    @abstractmethod
    def forward(self, x):
        """Compute the output and cache whatever backward needs."""

    @abstractmethod
    def backward(self, grad_out):
        """Receive dLoss/dOutput, store parameter gradients, return dLoss/dInput."""

    def parameters(self) -> list:
        """Learnable tensors. Layers without parameters keep this empty default."""
        return []

    def gradients(self) -> list:
        """Gradients in the same order as parameters()."""
        return []

    def zero_grad(self):
        """Reset gradients in place. Assumes each gradient supports item assignment
        like `grad[...] = 0` (for example NumPy arrays)."""
        for grad in self.gradients():
            grad[...] = 0

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, x):
        return self.forward(x)
