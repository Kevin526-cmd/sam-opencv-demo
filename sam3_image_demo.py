"""
SAM 3 + OpenCV demo: text-prompted segmentation with the SAM 3 image model.

Usage:
    python sam3_image_demo.py --prompt "person"                 # webcam
    python sam3_image_demo.py --prompt "cup" --source test.mp4  # video file (frame by frame)
    python sam3_image_demo.py --prompt "dog" --source cat.jpg   # single image
    python sam3_image_demo.py --source fruit.jpg --compare "grape,red grape,person"
                                                 # several prompts side by side

Keys (webcam / video mode, with the video window selected):
    t        type a new prompt in the window (Enter = apply, Esc = cancel);
             the video keeps running while you type
    s        save the current frame as PNG
    q / ESC  quit

Results go to --out-dir. Image runs also add a line to image_metrics.csv.

Note: webcam / video mode segments every frame independently, so object IDs
are not kept across frames. For tracking with consistent IDs, use
sam3_video_demo.py.
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image

from sam3_video_demo import OOM_HELP, DemoError, append_csv, color_for, safe_name

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
WINDOW = "SAM 3"


def load_image_model():
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Fail with a clear error instead of spilling into slow shared memory
        torch.cuda.set_per_process_memory_fraction(0.95)
    return Sam3Processor(build_sam3_image_model(device=device), device=device)


def read_image(path, max_side=2048):
    """Read an image, shrinking it to `max_side` pixels (0 = keep the original size).

    The network always works at 1008x1008, but the masks are produced at the
    size of the input image, so very large photos waste a lot of GPU memory.
    """
    if not os.path.isfile(path):
        raise DemoError(f"Image not found: {path}")
    # imdecode instead of imread: imread cannot open non-ASCII paths on Windows
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise DemoError(f"Cannot read this file as an image: {path}")
    scale = max_side / max(img.shape[:2]) if max_side > 0 else 1
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def segment_prompts(processor, frame_bgr, prompts, thr=0.5):
    """Segment one image with one or more prompts. The image is encoded only once.

    Returns (encode_seconds, [dict(prompt, masks, boxes, scores, seconds), ...]).
    """
    prompts = [p.strip() for p in prompts]
    if not prompts or not all(prompts):
        raise DemoError("The prompt is empty. Type a short noun phrase such as \"person\".")
    device = processor.device
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    processor.confidence_threshold = thr
    results = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        t0 = time.perf_counter()
        state = processor.set_image(Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
        sync()
        encode_seconds = time.perf_counter() - t0
        for p in prompts:
            t0 = time.perf_counter()
            out = processor.set_text_prompt(state=state, prompt=p)
            r = {k: out[k].detach().float().cpu().numpy() for k in ("boxes", "scores")}
            r["masks"] = out["masks"].detach().cpu().numpy().reshape(-1, *frame_bgr.shape[:2]) > 0.5
            results.append(dict(prompt=p, seconds=time.perf_counter() - t0, **r))
    return encode_seconds, results


def draw_results(frame_bgr, result, fps=None):
    """Draw masks, boxes and scores with OpenCV."""
    h, w = frame_bgr.shape[:2]
    vis = frame_bgr.copy()
    # Scale fonts and line widths with image size (1000 px wide as the baseline)
    k = max(0.7, w / 1000)
    lw = max(2, int(round(2 * k)))
    fs, ft = 0.5 * k, max(1, int(round(k)))
    bar = int(32 * k)

    labels = []
    for i, (mask, box, score) in enumerate(zip(result["masks"], result["boxes"], result["scores"])):
        c = color_for(i)
        vis[mask] = (0.45 * np.array(c) + 0.55 * vis[mask]).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, c, lw)
        x0, y0, x1, y1 = [int(v) for v in box[:4]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), c, max(1, lw // 2))
        labels.append((x0, y0, c, f"#{i + 1} {float(score):.2f}"))

    for x0, y0, c, text in labels:          # labels last, so masks never cover them
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        lx, ly = max(0, x0) + 2, max(y0, bar + 2) + 2
        cv2.rectangle(vis, (lx, ly), (lx + tw + 6, ly + th + base + 4), c, -1)
        cv2.putText(vis, text, (lx + 3, ly + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 0, 0), ft, cv2.LINE_AA)

    info = f'prompt: "{result["prompt"]}"   found: {len(result["scores"])}'
    if fps is not None:
        info += f"   FPS: {fps:.1f}"
    cv2.rectangle(vis, (0, 0), (w, bar), (0, 0, 0), -1)
    cv2.putText(vis, info, (int(10 * k), int(22 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * k,
                (255, 255, 255), max(2, ft + 1), cv2.LINE_AA)
    return vis


def make_grid(images, gap=12, tile=1080):
    """Tile same-sized images on a white background (portrait: up to 4 per row, else 2)."""
    h, w = images[0].shape[:2]
    scale = min(1, tile / max(h, w))
    images = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for im in images]
    h, w = images[0].shape[:2]
    cols = min(len(images), 4 if h > w else 2)
    rows = -(-len(images) // cols)
    grid = np.full((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), 255, np.uint8)
    for i, im in enumerate(images):
        y, x = (i // cols) * (h + gap), (i % cols) * (w + gap)
        grid[y:y + h, x:x + w] = im
    return grid


def save_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise DemoError(f"Cannot encode {path}")
    buf.tofile(path)            # works with non-ASCII folders too
    print(f"[info] saved {path}")


def show_fit(img, max_w=1280, max_h=720):
    """Show an image scaled down to fit the screen (saved files keep their size)."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imshow(WINDOW, img)


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def run_image(processor, args):
    prompts = args.compare.split(",") if args.compare else [args.prompt]
    frame = read_image(args.source, args.max_side)
    if processor.device == "cuda":
        # Warm-up: the first call is slower and would distort the measured time
        segment_prompts(processor, frame, prompts[:1], args.thr)
        torch.cuda.reset_peak_memory_stats()
    encode_s, results = segment_prompts(processor, frame, prompts, args.thr)
    peak = torch.cuda.max_memory_allocated() / 1024**3 if processor.device == "cuda" else 0
    images = []
    for r in results:
        images.append(draw_results(frame, r))
        save_png(os.path.join(args.out_dir, f"result_{safe_name(r['prompt'])}.png"), images[-1])
        print(f'[done] "{r["prompt"]}": {len(r["scores"])} objects, '
              f'{1000 * encode_s:.0f} ms image + {1000 * r["seconds"]:.0f} ms prompt')
        append_csv(os.path.join(args.out_dir, "image_metrics.csv"), dict(
            image=os.path.basename(args.source), size=f"{frame.shape[1]}x{frame.shape[0]}",
            prompt=r["prompt"], threshold=args.thr, objects=len(r["scores"]),
            image_encode_ms=round(1000 * encode_s), prompt_ms=round(1000 * r["seconds"]),
            peak_vram_gb=round(peak, 2)))
    if peak:
        print(f"[info] peak VRAM {peak:.2f} GB")
    vis = images[0]
    if len(images) > 1:
        vis = make_grid(images)
        save_png(os.path.join(args.out_dir, "comparison.png"), vis)

    if args.no_show:
        return
    print("[info] result window opened: press any key on it, or click X to close")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    show_fit(vis)
    while cv2.waitKey(100) == -1 and not window_closed():
        pass
    cv2.destroyAllWindows()


def run_stream(processor, args):
    webcam = args.source.isdigit()
    if not webcam and not os.path.isfile(args.source):
        raise DemoError(f"Video not found: {args.source}")
    cap = cv2.VideoCapture(int(args.source) if webcam else args.source)
    if not cap.isOpened():
        raise DemoError(f"Cannot open the webcam {args.source}. Is another program using it?" if webcam
                        else f"Cannot read this file as a video: {args.source}")
    if webcam:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # do not lag behind the live picture

    prompt, typing, fps_avg = args.prompt, None, None   # typing = text being edited, or None
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    running, frames = True, 0
    while running:
        ok, frame = cap.read()
        if not ok:
            if frames == 0:
                raise DemoError("No frames could be read from the source.")
            break
        frames += 1
        h, w = frame.shape[:2]
        if w > args.width:
            frame = cv2.resize(frame, (args.width, int(h * args.width / w)))

        t0 = time.perf_counter()
        _, (result,) = segment_prompts(processor, frame, [prompt], args.thr)
        fps = 1 / (time.perf_counter() - t0)
        fps_avg = fps if fps_avg is None else 0.9 * fps_avg + 0.1 * fps
        vis = draw_results(frame, result, fps_avg)

        shown = vis.copy()
        if typing is not None:
            y = shown.shape[0]
            cv2.rectangle(shown, (0, y - 40), (shown.shape[1], y), (0, 90, 160), -1)
            cv2.putText(shown, f"new prompt: {typing}_   (Enter = apply, Esc = cancel)", (10, y - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        show_fit(shown)

        # Handle every key pressed while this frame was being processed
        key = cv2.waitKey(1)
        while key != -1:
            key &= 0xFF
            if typing is not None:
                if key == 13:
                    prompt, typing = typing.strip() or prompt, None
                elif key == 27:
                    typing = None
                elif key == 8:
                    typing = typing[:-1]
                elif 32 <= key < 127:
                    typing += chr(key)
            elif key in (ord("q"), 27):
                running = False
                break
            elif key == ord("s"):
                save_png(os.path.join(args.out_dir, f"frame_{time.time_ns() // 10**6}.png"), vis)
            elif key == ord("t"):
                typing = ""
            key = cv2.waitKey(1)
        if window_closed():
            running = False

    cap.release()
    cv2.destroyAllWindows()
    print(f"[done] {frames} frames, last average {fps_avg:.1f} FPS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="person", help="text prompt (a short noun phrase)")
    ap.add_argument("--compare", default=None, help='image mode: comma-separated prompts, e.g. "grape,red grape"')
    ap.add_argument("--source", default="0", help="0 = webcam, or a path to a video / image")
    ap.add_argument("--thr", type=float, default=0.5, help="score threshold (the paper also evaluates at 0.5)")
    ap.add_argument("--width", type=int, default=960, help="webcam / video mode: frame width")
    ap.add_argument("--max-side", type=int, default=2048, help="image mode: shrink larger photos (0 = original size)")
    ap.add_argument("--out-dir", default="outputs", help="folder for the results")
    ap.add_argument("--no-show", action="store_true", help="image mode: save the result without opening a window")
    args = ap.parse_args()

    is_image = args.source.lower().endswith(IMAGE_EXTS)
    if args.compare and not is_image:
        raise DemoError("--compare needs an image as --source")
    if is_image:
        read_image(args.source, 64)             # check before the slow model load
    elif not args.source.isdigit() and not os.path.isfile(args.source):
        raise DemoError(f"File not found: {args.source}")
    os.makedirs(args.out_dir, exist_ok=True)
    print("[info] loading the SAM 3 image model...")
    processor = load_image_model()
    (run_image if is_image else run_stream)(processor, args)


if __name__ == "__main__":
    try:
        main()
    except DemoError as e:
        raise SystemExit(f"[error] {e}")
    except torch.OutOfMemoryError:
        raise SystemExit(f"[error] {OOM_HELP}")
