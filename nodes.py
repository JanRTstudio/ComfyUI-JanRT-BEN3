import hashlib
import json
import logging
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .ben3_model import DPTSegmentation

# Weights: ComfyUI/models/ben3/ (its own folder) or ComfyUI/models/background_removal/ (beside BiRefNet).
folder_paths.add_model_folder_path("ben3", os.path.join(folder_paths.models_dir, "ben3"))

# The released file: PramaLLC/BEN3 ben3.safetensors @ 65375e59. Its 371 tensors equal the original ben3.pth
# (sha256 9cdac727...) exactly (checked 2026-12-10). Any other file is refused.
KNOWN_SHA256 = {"07f3d2081eed076edc66ee9fd70531f507f6b9ee6d56e9ebc0627889b6d5dc9e": "ben3.safetensors (PramaLLC, 464 MB)"}
VERIFIED = ".janrt_verified.json"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LOG = "[JanRT BEN3]"


def ben3_files():
    """ben3/ files, plus BEN3 files in background_removal/ (the other files there belong to the core loader)."""
    names = list(folder_paths.get_filename_list("ben3"))
    try:
        names += [f for f in folder_paths.get_filename_list("background_removal") if "ben3" in f.lower() and f not in names]
    except KeyError:  # a ComfyUI without the core background-removal nodes
        pass
    names = [f for f in names if f.lower().endswith(".safetensors")]
    if not names:
        dirs = folder_paths.get_folder_paths("ben3") + (folder_paths.get_folder_paths("background_removal") if "background_removal" in folder_paths.folder_names_and_paths else [])
        logging.warning("%s no ben3.safetensors found. Looked in: %s", LOG, "; ".join(dirs))
    return names


def full_path(name):
    name = name.replace("\\", "/")
    for kind in ("ben3", "background_removal"):
        try:
            p = folder_paths.get_full_path(kind, name)
        except KeyError:
            p = None
        if p:
            return p
    raise FileNotFoundError(f"{LOG} {name} not found in models/ben3 or models/background_removal")


def check_weights(path):
    """Hash the file once (a few seconds), remember it beside the file, then re-check only its size and date."""
    st = os.stat(path)
    stamp = os.path.join(os.path.dirname(path), VERIFIED)
    try:
        with open(stamp, encoding="utf-8") as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    rec = seen.get(os.path.basename(path))
    if rec and rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime) and rec.get("sha256") in KNOWN_SHA256:
        return
    logging.info("%s checking %s (first load only)...", LOG, os.path.basename(path))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    if digest not in KNOWN_SHA256:
        raise ValueError(f"{os.path.basename(path)}: SHA-256 {digest} is not the released BEN3 file. "
                         "Download ben3.safetensors from PramaLLC/BEN3 (link in the pack's README).")
    seen[os.path.basename(path)] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": digest}
    try:
        with open(stamp, "w", encoding="utf-8") as f:
            json.dump(seen, f, indent=1)
    except OSError:
        pass  # read-only folder: hash again next time


class JanRTLoadBEN3:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ben3_name": (ben3_files(), {"tooltip": "ben3.safetensors from PramaLLC/BEN3, in models/ben3 or models/background_removal"})}}

    @classmethod
    def VALIDATE_INPUTS(cls, ben3_name):
        return True  # a name saved on Windows (with \) still loads elsewhere; full_path() resolves it

    RETURN_TYPES = ("BEN3_MODEL",)
    FUNCTION = "load"
    CATEGORY = "JanRT/background removal"

    def load(self, ben3_name):
        path = full_path(ben3_name)
        check_weights(path)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        model = DPTSegmentation()
        # The checkpoint keeps transformers 4.x names (encoder.layer.N...); transformers 5.x nests the DINOv3 blocks one
        # level deeper (encoder.model.layer.N...). Rename only those keys; strict=True still checks every tensor.
        want = set(model.state_dict())
        sd = {(k.replace("encoder.layer.", "encoder.model.layer.", 1)
               if k not in want and k.replace("encoder.layer.", "encoder.model.layer.", 1) in want else k): v
              for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
        return (model.eval().half(),)  # as the official class: fp16 weights under fp16 autocast on CUDA


class JanRTBEN3RemoveBackground:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ben3_model": ("BEN3_MODEL",), "image": ("IMAGE",),
                             "hypothesis": (["auto", "1", "2", "3"], {"default": "auto", "tooltip": "BEN3 predicts 3 masks; auto takes the one its score head rates best"}),
                             "batch_size": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "images (or video frames) per pass"})}}

    RETURN_TYPES = ("MASK", "MASK")
    RETURN_NAMES = ("mask", "all_hypotheses")
    OUTPUT_TOOLTIPS = ("the subject is white, like core Remove Background: Invert Mask, then Join Image with Alpha", "all 3 masks per image, in order")
    FUNCTION = "run"
    CATEGORY = "JanRT/background removal"

    @torch.inference_mode()
    def run(self, ben3_model, image, hypothesis, batch_size):
        dev = mm.get_torch_device()
        model = ben3_model.to(dev)
        B, H, W, _ = image.shape
        out, allh = [], []
        pbar = comfy.utils.ProgressBar(B)
        for i in range(0, B, batch_size):
            # as the official BEN3._rgb_arrays_to_tensor: uint8 RGB, cv2 INTER_LANCZOS4 to 1024x1024, /255
            u8 = (image[i:i + batch_size].clamp(0, 1) * 255).round().byte().cpu().numpy()
            x = np.stack([cv2.resize(f, (1024, 1024), interpolation=cv2.INTER_LANCZOS4) for f in u8])
            x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
            x = (x - MEAN.to(dev)) / STD.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                masks, score = model(x)
                masks = torch.sigmoid(masks)
            pick = score.argmax(dim=1) if hypothesis == "auto" else torch.full((masks.shape[0],), int(hypothesis) - 1, device=dev)
            best = masks[torch.arange(masks.shape[0], device=dev), pick][:, None]
            out.append(F.interpolate(best.float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0].clamp(0, 1).cpu())
            allh.append(F.interpolate(masks.float(), size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1).flatten(0, 1).cpu())
            pbar.update(x.shape[0])
        ben3_model.to(mm.unet_offload_device())
        return (torch.cat(out), torch.cat(allh))


NODE_CLASS_MAPPINGS = {"JanRTLoadBEN3": JanRTLoadBEN3, "JanRTBEN3RemoveBackground": JanRTBEN3RemoveBackground}
NODE_DISPLAY_NAME_MAPPINGS = {"JanRTLoadBEN3": "Load BEN3", "JanRTBEN3RemoveBackground": "BEN3 Remove Background"}
