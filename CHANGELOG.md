# Changelog

## v0.1.0 (2026-12-10)

First release, from the JanRT Studio video on background removal in ComfyUI:

- **Load BEN3** and **BEN3 Remove Background** (image to mask, like core Remove Background), with the BEN3 network copied verbatim from PramaLLC/BEN3.
- **Matches the official code.** On our 9 test images, the masks match the official `BEN3` class at 42-62 dB PSNR (IoU at 0.5 of 0.995 or more).
- **Works with transformers 4.56+ and 5.x.** The official loader fails on transformers 5.x (the DINOv3 blocks were renamed); this loader renames those keys only and still checks every tensor.
- **Weights check.** The loader hashes the file on first load and refuses anything but the released `ben3.safetensors`.
