"""Allow the model catalogue to be inspected without the optional torch dependency."""

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError:
    torch = None
    functional = None

    class _MissingModule:
        def __init__(self, *args, **kwargs):
            raise ImportError("Install EpiAI[torch] to instantiate a neural network.")

    class _MissingTorch:
        Module = _MissingModule

    nn = _MissingTorch()

__all__ = ["torch", "nn", "functional"]
