# Notices

- `ben3_model.py` is the BEN3 network from **PramaLLC/BEN3** `ben3.py` (https://huggingface.co/PramaLLC/BEN3), MIT, Copyright (c) Prama LLC: copied verbatim (lines 23-269 at revision `65375e59`, the same as lines 20-266 at `7b3e49e2`). Only the imports are trimmed; the original's video writer, image helpers and Hub download code are not included.
- `nodes.py` and `__init__.py` are ours (MIT, JanRT Studio). The preprocessing follows the official `BEN3` class: Lanczos resize to 1024 x 1024 with OpenCV, ImageNet normalisation, fp16 autocast, and the score head's pick among the three masks.
- Weights are not included. `ben3.safetensors` is Prama LLC's release (MIT, "subject to applicable third-party licensing terms"). Its DINOv3 ViT-B/16 encoder weights follow Meta's DINOv3 License: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
