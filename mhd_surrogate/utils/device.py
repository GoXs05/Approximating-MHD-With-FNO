
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def get_device(prefer_gpu: bool = True) -> "torch.device":
    if torch is None:
        raise RuntimeError("torch is required for device selection")
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
