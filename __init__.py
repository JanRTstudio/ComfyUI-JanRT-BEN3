"""ComfyUI-JanRT-BEN3: BEN3 background removal (PramaLLC, MIT) in ComfyUI. A small pinned node by JanRT Studio.
Weights: ben3.safetensors from PramaLLC/BEN3 in models/ben3 (or models/background_removal). Output is a MASK like core
Remove Background, so the same Invert Mask and Join Image with Alpha follow."""
import logging

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError as e:  # keep ComfyUI starting; say what to fix
    logging.error("[JanRT BEN3] not loaded: %s. BEN3 needs transformers 4.56 or newer (DINOv3) and opencv-python: "
                  "run  python -m pip install -r custom_nodes/ComfyUI-JanRT-BEN3/requirements.txt  with ComfyUI's Python.", e)
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
