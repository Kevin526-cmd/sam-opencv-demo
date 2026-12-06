# SAM 3 + OpenCV Demo

A small demo of **SAM 3: Segment Anything with Concepts** (Meta, ICLR 2026), built for a course paper presentation on OpenCV and deep learning.

You give SAM 3 a short text prompt such as `"person"` or `"red grape"`. It finds, segments, and (in video) tracks **every** matching object. OpenCV handles the image and video input/output and draws the results.

- Paper: https://arxiv.org/abs/2511.16719
- Meta's paper page: https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- Official code: https://github.com/facebookresearch/sam3
- Model weights (gated, request access): https://huggingface.co/facebook/sam3

> This repo contains only demo scripts. The model, code, and weights belong to Meta and are used under the SAM License. The weights are **not** included here.

---

## What SAM 3 does

| | SAM 1 / SAM 2 | SAM 3 |
|---|---|---|
| Task | Promptable Visual Segmentation (PVS) | Promptable Concept Segmentation (PCS) |
| Prompt | a click, box, or mask | a short noun phrase and/or example boxes |
| Output | **one** object per prompt | **all** matching objects, each with its own ID |

Key ideas from the paper:
- **Detector + tracker** that share one Perception Encoder backbone. The detector is DETR-based; the tracker inherits SAM 2's memory-based design.
- **Presence head**: a global token first predicts whether the concept appears in the image at all, and each query only handles localization. This cuts false detections for prompts that are not present.
- **Data engine**: a human + AI annotation loop that produced the SA-Co dataset (about 4M unique concept labels).

---

## Results

<!-- Replace these with your own result images in results/ -->

| Prompt | Result | What it shows |
|---|---|---|
| `"paper bag"` | ![paper bag](results/result_paper_bag.png) | One text prompt finds all 4 bags |
| `"grape"` | ![grape](results/result_grape.png) | Each grape is segmented separately, even when they overlap |
| `"red grape"` vs `"purple grape"` | ![red grape](results/result_red_grape.png) ![purple grape](results/result_purple_grape.png) | An adjective changes which instances are selected |
| `"person"` (not in the image) | ![person](results/result_person.png) | The presence head returns 0 objects instead of guessing |

Video tracking: see `results/` for the tracked videos (`sam3_<prompt>.mp4`).

---

## Files

| File | Description |
|---|---|
| `sam3_image_demo.py` | Text-prompted segmentation on a single image, a video file (frame by frame), or a webcam |
| `sam3_video_demo.py` | Video tracking with the SAM 3 video predictor; writes `sam3_<prompt>.mp4` with consistent object IDs |

---

## Setup

Tested on **Windows** with an **NVIDIA RTX 4060 Laptop GPU (8 GB)**, Python 3.12, PyTorch 2.10 + CUDA 12.8.

### 1. Requirements
- NVIDIA GPU with a recent driver (`nvidia-smi` should show CUDA 12.6 or newer)
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) and [Git](https://git-scm.com)
- A Hugging Face account with access approved for [facebook/sam3](https://huggingface.co/facebook/sam3)

### 2. Create the environment
Open **Anaconda Prompt** and run:

```bash
conda create -y -n sam3 python=3.12
conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

Check that PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. Install SAM 3

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e ".[notebooks]"
pip install opencv-python huggingface_hub
```

Copy `sam3_image_demo.py` and `sam3_video_demo.py` from this repo into the `sam3` folder.

### 4. Windows-only fixes
These are needed on Windows (not on Linux):

```bash
pip install "setuptools<81"           # SAM 3 still imports pkg_resources
pip install -U "triton-windows<3.7"   # Triton build for Windows, matching PyTorch 2.10
```

### 5. Log in to Hugging Face

```bash
hf auth login
```

Paste a **Read** access token from https://huggingface.co/settings/tokens. Never commit your token.

**Optional:** to store the model weights (about 3.5 GB) on another drive, set `HF_HOME` before logging in:

```bash
setx HF_HOME E:\hf_cache
set HF_HOME=E:\hf_cache
```

---

## Usage

Run these from inside the `sam3` folder. The first run downloads the weights.

**Single image**
```bash
python sam3_image_demo.py --source path/to/image.jpg --prompt "paper bag"
```
The result is saved as `result_<prompt>.png`. Add `--no-show` to skip the preview window.

**Webcam (live demo)**
```bash
python sam3_image_demo.py --prompt "person" --width 640
```
Keys: `t` = type a new prompt, `s` = save frame, `q` / `Esc` = quit.

**Video tracking**
```bash
python sam3_video_demo.py --video path/to/video.mp4 --prompt "person" --prompt2 "dog"
```
This writes `sam3_person.mp4` and `sam3_dog.mp4`. Use short clips (10-20 s, 720p or lower) with a handful of objects; video memory and time grow with the number of tracked objects.

**Prompt tips:** use short English noun phrases, such as `"cup"`, `"car"`, `"red apple"`, or `"striped cat"`. SAM 3 is not designed for long sentences or prompts that need reasoning.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `CondaToSNonInteractiveError` | Run `conda tos accept --override-channels --channel <URL>` for each channel listed in the message |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` |
| `No module named 'triton'` (Windows) | `pip install -U "triton-windows<3.7"` |
| `CUDA out of memory` | Use a shorter or lower-resolution video, or a smaller `--width` |
| Hugging Face symlink warning on Windows | Harmless; the cache just uses a bit more disk space |

---

## Citation

```bibtex
@misc{carion2025sam3,
  title         = {SAM 3: Segment Anything with Concepts},
  author        = {Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and others},
  year          = {2025},
  eprint        = {2511.16719},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgements

SAM 3 is developed by Meta. All credit for the model, training data, and official code goes to the authors. This repo only adds OpenCV demo scripts on top of the official release.
