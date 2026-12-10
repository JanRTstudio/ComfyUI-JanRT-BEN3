# ComfyUI-JanRT-BEN3

[BEN3](https://huggingface.co/PramaLLC/BEN3) background removal by Prama LLC, in ComfyUI: an image in, a mask out, like ComfyUI's own **Remove Background** node. From the JanRT Studio video on background removal in ComfyUI.

- **The official network, verbatim.** `ben3_model.py` is BEN3's own model code (MIT). On our 9 test images, the masks match the official code at 42-62 dB PSNR.
- **Works on transformers 5.x.** The official loader fails there because the DINOv3 blocks were renamed. This one renames only those keys and still checks every tensor.
- **Checked weights.** On first load the node hashes the model file (a few seconds) and refuses anything but the released one.

> **Why a separate pack?** When we made the video, BEN3 had no ComfyUI node in core. This one is small enough to read in one sitting (about 150 lines of ours).
> - It has **no network access**: no downloads, no update checks, no telemetry.
> - It is frozen: it never updates itself, so nothing new reaches your ComfyUI unless you pull a new version yourself.
>
> When ComfyUI supports BEN3 natively, prefer that.

## Install

Made on ComfyUI v0.48.0. Update ComfyUI first.

```
cd ComfyUI/custom_nodes
git clone --branch v0.1.0 https://github.com/JanRTstudio/ComfyUI-JanRT-BEN3
```

No git? On this page, **Releases > v0.1.0 > Source code (zip)**, and unzip it into `ComfyUI/custom_nodes`.

It needs `transformers` 4.56 or newer (for DINOv3) and `opencv-python`. Recent ComfyUI installs already have both. If the console says `[JanRT BEN3] not loaded`, run this with ComfyUI's Python (portable: `python_embeded\python.exe`):

```
python -m pip install -r ComfyUI/custom_nodes/ComfyUI-JanRT-BEN3/requirements.txt
```

Restart ComfyUI: the nodes are under **JanRT/background removal**.

## Weights: `ComfyUI/models/ben3/`

| File | Size | SHA-256 |
|---|---|---|
| [`ben3.safetensors`](https://huggingface.co/PramaLLC/BEN3/blob/65375e59851e9ce58ca5033bfa44f4ff75aa00d5/ben3.safetensors) | 464 MB | `07f3d2081eed076edc66ee9fd70531f507f6b9ee6d56e9ebc0627889b6d5dc9e` |

```
hf download PramaLLC/BEN3 ben3.safetensors --revision 65375e59851e9ce58ca5033bfa44f4ff75aa00d5 --local-dir ComfyUI/models/ben3
```

It is Prama LLC's own file. Its 371 tensors are exactly those of their original `ben3.pth`. `ComfyUI/models/background_removal/`, beside BiRefNet, works too.

## Nodes

**Load BEN3** loads `ben3.safetensors`.

**BEN3 Remove Background** outputs a `mask` where the subject is white, the same as core **Remove Background**. So the next steps are the same: **Invert Mask**, then **Join Image with Alpha** with your image, then **Save Image** as PNG.

| Input | Meaning |
|---|---|
| `hypothesis` | BEN3 draws three masks and scores them. `auto` takes the best-scored one; `1`-`3` pick one yourself. The `all_hypotheses` output has all three. |
| `batch_size` | Images per pass. Video frames work too: a batch of frames in, a batch of masks out. |

BEN3 runs at 1024 x 1024 inside, whatever the size of your image; the mask is scaled back to it. A ready-made workflow is in `example_workflows/ben3_remove_background.json`: in ComfyUI, open **Templates**, then this pack.

## What it's good at

These results come from our tests on a 16 GB card (RTX 4070 Ti SUPER), at 0.4-0.7s per image:

- **Thin things:** bike spokes come out whole, among the best of the seven models we tested.
- **Hair:** a smooth outline. Fine flyaways are dropped.
- **Glass:** like every mask model, it keeps what you see through the glass. A mask can't take the café out of a wine glass.

## Licence

Our code is MIT (see `LICENSE`, `NOTICE.md`). BEN3 is Prama LLC's model, MIT. Its DINOv3 encoder weights follow Meta's [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
