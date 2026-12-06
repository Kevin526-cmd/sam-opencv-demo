"""
SAM 3 + OpenCV demo: text-prompted segmentation with the SAM 3 image model.

Usage:
    python sam3_image_demo.py --prompt "person"                 # webcam
    python sam3_image_demo.py --prompt "cup" --source test.mp4  # video file (frame by frame)
    python sam3_image_demo.py --prompt "dog" --source cat.jpg   # single image

Keys (webcam / video mode):
    t        type a new text prompt in the terminal
    s        save the current frame as PNG
    q / ESC  quit

Note: webcam / video mode segments every frame independently, so object IDs
are not kept across frames. For tracking with consistent IDs, use
sam3_video_demo.py.
"""
import argparse
import time

import cv2
import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def color_for(i):
    # Deterministic color per object index
    rng = np.random.default_rng(i * 9973 + 7)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def draw_results(frame_bgr, masks, boxes, scores, prompt, thr, fps=None):
    h, w = frame_bgr.shape[:2]
    overlay = frame_bgr.copy()
    masks, boxes, scores = to_numpy(masks), to_numpy(boxes), to_numpy(scores)
    if masks.ndim == 4:          # [N,1,H,W] -> [N,H,W]
        masks = masks[:, 0]

    # Scale fonts and line widths with image size (1000 px wide as the baseline)
    k = max(1.0, w / 1000)
    lw = max(2, int(round(2 * k)))
    fs = 0.5 * k
    ft = max(1, int(round(k)))
    bar = int(32 * k)

    kept = 0
    for i in range(len(scores)):
        s = float(scores[i])
        if s < thr:
            continue
        kept += 1
        c = color_for(i)
        m = masks[i]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        m = m > 0.5
        overlay[m] = (0.45 * np.array(c) + 0.55 * overlay[m]).astype(np.uint8)

        # Mask outline
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, c, lw)

        # Bounding box (boxes are xyxy in pixels)
        x0, y0, x1, y1 = [int(v) for v in boxes[i][:4]]
        cv2.rectangle(overlay, (x0, y0), (x1, y1), c, max(1, lw // 2))
        # Label inside the top-left corner of the box, on a solid background,
        # so labels of neighbouring objects do not overlap
        label = f"#{kept} {s:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        lx, ly = x0 + 2, max(y0, bar + 2) + 2
        cv2.rectangle(overlay, (lx, ly), (lx + tw + 6, ly + th + base + 4), c, -1)
        cv2.putText(overlay, label, (lx + 3, ly + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), ft, cv2.LINE_AA)

    info = f'prompt: "{prompt}"   found: {kept}'
    if fps is not None:
        info += f"   FPS: {fps:.1f}"
    cv2.rectangle(overlay, (0, 0), (w, bar), (0, 0, 0), -1)
    cv2.putText(overlay, info, (int(10 * k), int(22 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * k,
                (255, 255, 255), max(2, ft + 1), cv2.LINE_AA)
    return overlay


def show_fit(win, img, max_w=1280, max_h=720):
    """Show an image scaled down to fit the screen (saved files keep full resolution)."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, disp)
    cv2.resizeWindow(win, disp.shape[1], disp.shape[0])


def run_one(processor, frame_bgr, prompt):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    state = processor.set_image(Image.fromarray(rgb))
    out = processor.set_text_prompt(state=state, prompt=prompt)
    return out["masks"], out["boxes"], out["scores"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="person", help="text prompt (a short noun phrase)")
    ap.add_argument("--source", default="0", help="0 = webcam, or a path to a video / image")
    ap.add_argument("--thr", type=float, default=0.5, help="score threshold (the paper also evaluates at 0.5)")
    ap.add_argument("--width", type=int, default=960, help="resize frames to this width for speed (webcam / video mode)")
    ap.add_argument("--no-show", action="store_true", help="image mode: save the result without opening a window")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}, loading SAM 3 model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    prompt = args.prompt

    # Single image
    if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(args.source)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            masks, boxes, scores = run_one(processor, frame, prompt)
        vis = draw_results(frame, masks, boxes, scores, prompt, args.thr)
        out_name = f"result_{''.join(ch if ch.isalnum() else '_' for ch in prompt)}.png"
        cv2.imwrite(out_name, vis)
        print(f"[info] saved {out_name}")
        if args.no_show:
            return
        print("[info] result window opened: press any key on it, or click X to close")
        show_fit("SAM 3", vis)
        while True:
            if cv2.waitKey(100) != -1:
                break
            if cv2.getWindowProperty("SAM 3", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        return

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {args.source}")

    fps_avg = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > args.width:
            frame = cv2.resize(frame, (args.width, int(h * args.width / w)))

        t0 = time.time()
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            masks, boxes, scores = run_one(processor, frame, prompt)
        dt = time.time() - t0
        fps_avg = 1 / dt if fps_avg is None else 0.9 * fps_avg + 0.1 / dt

        vis = draw_results(frame, masks, boxes, scores, prompt, args.thr, fps_avg)
        show_fit("SAM 3", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            fn = f"sam3_{int(time.time())}.png"
            cv2.imwrite(fn, vis)
            print(f"[info] saved {fn}")
        if key == ord("t"):
            new_p = input("new prompt: ").strip()
            if new_p:
                prompt = new_p

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
