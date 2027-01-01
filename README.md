# SAM 3 + OpenCV Demo

A small demo of **SAM 3: Segment Anything with Concepts** (Meta, ICLR 2026), built for a course paper presentation on OpenCV and deep learning.

You give SAM 3 a short text prompt such as `"person"` or `"red grape"`. It finds, segments, and (in video) tracks **every** matching object. OpenCV handles the image and video input/output and draws the results.

- Paper: https://arxiv.org/abs/2511.16719
- Meta's paper page: https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- Official code: https://github.com/facebookresearch/sam3
- Model weights (gated, request access): https://huggingface.co/facebook/sam3

> **This repo contains only our demo scripts and results.** The SAM 3 model, weights and official code belong to Meta and are used under the SAM License: https://github.com/facebookresearch/sam3. They are **not** included here.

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

All numbers below were measured on an RTX 4060 Laptop GPU (8 GB).

### Images: the prompt decides what is selected

![dogs](results/dogs_3.jpg)

| Prompt | Objects found | What it shows |
|---|---|---|
| `"dog"` | 3 | One prompt finds every matching object |
| `"white dog"` | 2 | An adjective narrows the selection |
| `"black dog"` | 1 | |
| `"cat"` (not in the photo) | 0 | SAM 3 returns nothing instead of guessing |

A crowded scene: `"car"` finds 54 objects and `"red car"` finds 5. We did not check these counts by hand, because many cars are tiny.

![parking lot](results/parking.jpg)

`"paper bag"` finds all 4 bags in another photo: [result](results/result_paper_bag.png).

### Video tracking

![soccer](results/soccer_tracking.jpg)

Two 5 s soccer clips at 10 frames per second (50 frames each):

| Prompt | Distinct objects | Time per frame | Peak VRAM | Video |
|---|---|---|---|---|
| `"ball"` | 1 | 0.52 s | 5.41 GB | [soccer_ball.mp4](results/soccer_ball.mp4) |
| `"person"` | 5 | 0.89 s | 5.38 GB | [soccer_person.mp4](results/soccer_person.mp4) |

In the frames we checked, the ball keeps its ID while it is thrown to another player, and all 5 people keep their IDs.

A harder clip: a busy street at night, 10 s at 15 frames per second (150 frames):

![street](results/tracking_person.jpg)

| Prompt | Distinct objects | Most in one frame | Time per frame | Peak VRAM |
|---|---|---|---|---|
| `"person"` ([video](results/sam3_person.mp4)) | 38 | 27 | 3.04 s | 5.38 GB |
| `"elephant"` (not in the video) | 0 | 0 | 0.42 s | 5.41 GB |

The time per frame grows with the number of tracked objects. This is not real time on a laptop GPU.

### Speed on a single photo

Measured on the fruit photo below: 317 ms to encode the photo once, then 135-228 ms per prompt. Peak VRAM: 5.46 GB.

### Where it fails

- **Split object:** this photo shows 4 dogs, but `"dog"` finds 5. The dog at the back is partly hidden, and its body is counted as another dog.
  ![four dogs](results/dogs_4.jpg)
- **Adjectives are not always judged like a person would:** `"grape"` finds 26 and `"red grape"` 22, but `"purple grape"` finds 0, although some grapes look dark purple.
  ![fruit](results/fruit.jpg)
- **ID switch:** in the street clip, ID 15 leaves the picture on the right and is given to a different person near the end. Other people who cross in front of each other mostly keep their ID (for example IDs 5, 13, 22 and 24).
- **Pictures of people:** people on billboards are also counted as `"person"` (IDs 0 and 12), so 38 is not the number of real pedestrians.

### Why it now fits in 8 GB

The first version of the video script filled all 8 GB, spilled into shared system memory and needed about 48 s per frame. `sam3_video_demo.py` fixes this without changing the official code:

1. Frames stay in CPU memory as float16 and are sent to the GPU one at a time. The default mp4 loader keeps the whole clip on the GPU as float32, about 12 MB per frame.
2. The tracker's memory of past frames is stored on the CPU.
3. New objects are tracked in groups of 4. With 18 people in one batch, the memory attention alone needed several GB.
4. Finished masks are drawn right away and dropped.
5. The text encoder (1.3 GB) leaves the GPU once the prompt is encoded.

---

## Files

| File | Description |
|---|---|
| `sam3_app.py` | Demo page in the browser, for photos and videos; runs only on your own computer |
| `sam3_image_demo.py` | Text-prompted segmentation on a photo, a video file (frame by frame), or a webcam; can compare several prompts |
| `sam3_video_demo.py` | Video tracking with consistent object IDs; writes `sam3_<prompt>.mp4` |

The app and the image script import functions from the other scripts, so keep all three files together.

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

Copy the three `sam3_*.py` files from this repo into the `sam3` folder.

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

Run these from inside the `sam3` folder. The first run downloads the weights. Results go to `outputs/` (change it with `--out-dir`).

**Demo page in the browser**
```bash
python sam3_app.py --samples path/to/folder
```
Opens http://127.0.0.1:7860. Choose a photo or video, type a prompt, press Run. `--samples` is optional and lists the files of a folder in the page. No extra packages are needed, except for iPhone HEIC photos: `pip install pillow-heif` (optional). Only one model is loaded at a time, so the first run after switching tabs takes about 20-30 s longer.

![demo page](results/app_page.jpg)

**Single image**
```bash
python sam3_image_demo.py --source path/to/image.jpg --prompt "paper bag"
python sam3_image_demo.py --source path/to/image.jpg --compare "grape,red grape,person"
```
`--compare` also writes a side-by-side `comparison.png`. Add `--no-show` to skip the preview window. Photos are reduced to 2048 px; use `--max-side 0` to keep the original size.

**Webcam (live demo)**
```bash
python sam3_image_demo.py --prompt "person" --width 640
```
Keys: `t` = type a new prompt in the video window (Enter = apply, Esc = cancel), `s` = save frame, `q` / `Esc` = quit. Switch the keyboard to English input first. We measured about 2 frames per second, using a video file as the source.

**Video tracking**
```bash
python sam3_video_demo.py --video path/to/video.mp4 --prompt "person" --prompt2 "elephant"
```
By default it uses the first 10 s at 15 frames per second. Shorten a run with `--seconds` and `--fps`; `--start` skips the beginning. `--width` only changes the size of the output, because the network always works at 1008x1008. On Windows the output is H.264, which plays in browsers and PowerPoint.

Both scripts add their measured numbers to `image_metrics.csv` / `video_metrics.csv`.

**No internet during the demo?** Once the weights are downloaded, run `set HF_HUB_OFFLINE=1` first.

**Prompt tips:** use short English noun phrases, such as `"cup"`, `"car"`, `"red apple"`, or `"striped cat"`. SAM 3 is not designed for long sentences or prompts that need reasoning.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `CondaToSNonInteractiveError` | Run `conda tos accept --override-channels --channel <URL>` for each channel listed in the message |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` |
| `No module named 'triton'` (Windows) | `pip install -U "triton-windows<3.7"` |
| `Out of GPU memory` | Close other programs that use the GPU, then try fewer `--seconds` or a lower `--fps` |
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

Dog and parking lot photos: [Pexels](https://www.pexels.com), by the users guvo59, atomlaborblog and wendywei. Fruit photo and night street video: also Pexels. Soccer video: [Mixkit](https://mixkit.co). The original media files are not included, only our results.
