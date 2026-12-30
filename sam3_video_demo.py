"""
SAM 3 + OpenCV demo: video tracking with the SAM 3 video predictor
(detection + tracking, so every object keeps the same ID across frames).

Usage:
    python sam3_video_demo.py --video input.mp4 --prompt "person"
    python sam3_video_demo.py --video input.mp4 --prompt "person" --prompt2 "elephant"

Output (in --out-dir):
    sam3_<prompt>.mp4   each object drawn with a fixed color and ID
    video_metrics.csv   one line per run: objects, time per frame, peak VRAM

Tuned for a GPU with 8 GB of VRAM. What limits memory is the number of frames
and the number of tracked objects, so use --seconds and --fps to shorten a clip.
--width only changes the size of the output video and masks: the network always
resizes every frame to 1008x1008.

Use --prompt2 for something that is NOT in the video to show that the presence
head avoids false detections (it should output 0 objects).
"""
import argparse
import csv
import functools
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch


class DemoError(Exception):
    """A problem the user can fix; shown as a short message without a traceback."""


OOM_HELP = ("Out of GPU memory. Close other programs that use the GPU, or use a "
            "shorter clip (--seconds), fewer frames (--fps) or a prompt that "
            "matches fewer objects.")


# How many objects the tracker processes at once. Lower = less VRAM, a bit slower.
OBJECTS_PER_BATCH = 4


def color_for(obj_id):
    rng = np.random.default_rng(int(obj_id) * 9973 + 7)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def safe_name(prompt):
    """ASCII-only file name part, because OpenCV cannot write non-ASCII paths on Windows."""
    name = "".join(ch if ch.isascii() and ch.isalnum() else "_" for ch in prompt.strip())
    return name if name.strip("_") else "prompt"


def load_video_predictor(objects_per_batch=OBJECTS_PER_BATCH):
    if not torch.cuda.is_available():
        raise DemoError("The video predictor needs an NVIDIA GPU (local, or a Colab T4/L4/A100).")
    from sam3.model_builder import build_sam3_video_predictor

    # Without a limit, the Windows driver silently spills into (very slow) shared
    # system memory when VRAM is full. Fail with a clear error instead.
    torch.cuda.set_per_process_memory_fraction(0.95)

    # async_loading_frames keeps frames in a lazy CPU list. With the default
    # loader, the official code moves the whole video back to the GPU even if
    # offload_video_to_cpu=True is requested.
    predictor = build_sam3_video_predictor(gpus_to_use=[0], async_loading_frames=True)

    # The tracker stores a memory for every object on every frame. The official
    # code does not pass offload_state_to_cpu on when it adds new objects, so set
    # it here as the default.
    tracker = predictor.model.tracker
    tracker.init_state = functools.partial(tracker.init_state, offload_state_to_cpu=True)

    # Objects that first appear on the same frame are normally tracked as one big
    # batch, and the memory attention for e.g. 18 people then needs several GB.
    # Register them in small groups instead; the model already supports several
    # groups, because objects that appear on different frames are kept apart.
    model = predictor.model
    add_objects = model._tracker_add_new_objects

    def add_in_groups(*, new_obj_ids, new_obj_masks, tracker_states_local, **kwargs):
        for i in range(0, len(new_obj_ids), objects_per_batch):
            tracker_states_local = add_objects(
                new_obj_ids=new_obj_ids[i:i + objects_per_batch],
                new_obj_masks=new_obj_masks[i:i + objects_per_batch],
                tracker_states_local=tracker_states_local, **kwargs)
        return tracker_states_local

    model._tracker_add_new_objects = add_in_groups
    return predictor


def extract_frames(video_path, folder, width=960, fps=15.0, seconds=10.0, start=0.0):
    """Write a shortened, resized copy of the video as JPEG frames. Returns (count, fps)."""
    if not os.path.isfile(video_path):
        raise DemoError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise DemoError(f"Cannot read this file as a video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= src_fps <= 1000:
        src_fps = 25.0
    out_fps = min(fps, src_fps) if fps > 0 else src_fps
    first = int(round(start * src_fps))
    limit = int(round(seconds * out_fps)) if seconds > 0 else None

    n = idx = 0
    while limit is None or n < limit:
        ok = cap.grab()
        if not ok:
            break
        if idx >= first and (idx - first) * out_fps / src_fps >= n - 1e-6:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            new_w = min(w, width) if width > 0 else w
            new_h = int(round(h * new_w / w))
            new_w, new_h = new_w // 2 * 2, new_h // 2 * 2   # H.264 needs even sizes
            if (new_w, new_h) != (w, h):
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(folder, f"{n}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        idx += 1
    cap.release()
    if n == 0:
        raise DemoError(f"No frames could be read from {video_path} (is --start past the end?)")
    return n, out_fps


def open_writer(path, fps, size):
    """Prefer H.264, which browsers and PowerPoint can play; fall back to mp4v."""
    if os.name == "nt":
        w = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if w.isOpened():
            return w, "h264"
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise DemoError(f"Cannot write the output video: {path}")
    return w, "mp4v"


def draw_tracks(frame, outputs, prompt, idx):
    """Draw one frame. Returns (image, ids of the visible objects)."""
    h, w = frame.shape[:2]
    vis = frame.copy()
    k = max(0.6, w / 960)
    visible, labels = [], []
    for oid, mask, prob in zip(outputs["out_obj_ids"], outputs["out_binary_masks"], outputs["out_probs"]):
        m = np.asarray(mask).squeeze().astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            continue
        visible.append(int(oid))
        c = color_for(oid)
        sel = m > 0
        vis[sel] = (0.5 * np.array(c) + 0.5 * vis[sel]).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, c, 2)
        x0, y0, _, _ = cv2.boundingRect(m)
        labels.append((x0, y0, c, f"ID {int(oid)}  {float(prob):.2f}"))

    bar = int(34 * k)
    for x0, y0, c, text in labels:          # labels last, so masks never cover them
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, 1)
        x0 = max(0, min(x0, w - tw - 6))
        y0 = max(bar, y0 - th - base - 4)
        cv2.rectangle(vis, (x0, y0), (x0 + tw + 6, y0 + th + base + 4), c, -1)
        cv2.putText(vis, text, (x0 + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (w, bar), (0, 0, 0), -1)
    cv2.putText(vis, f'prompt: "{prompt}"   objects: {len(visible)}   frame: {idx}',
                (int(10 * k), int(23 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * k,
                (255, 255, 255), 2, cv2.LINE_AA)
    return vis, visible


def track_video(predictor, video_path, prompt, out_path,
                width=960, fps=15.0, seconds=10.0, start=0.0, progress=None):
    """Track `prompt` through a clip and write the annotated video to `out_path`.

    `progress(done, total)` is called when tracking starts (done = 0) and after
    every written frame. Returns a dict with measured numbers.
    """
    prompt = prompt.strip()
    if not prompt:
        raise DemoError("The prompt is empty. Type a short noun phrase such as \"person\".")

    folder = tempfile.mkdtemp(prefix="sam3_frames_")
    session_id = writer = None
    text_encoder = predictor.model.detector.backbone.language_backbone
    try:
        total, out_fps = extract_frames(video_path, folder, width, fps, seconds, start)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t_start = time.perf_counter()
        session_id = predictor.handle_request(dict(
            type="start_session", resource_path=folder, offload_video_to_cpu=True))["session_id"]

        # The text encoder is only needed once, to encode the prompt. Its result is
        # cached in the session, so the weights can leave the GPU afterwards.
        text_encoder.cuda()
        predictor.handle_request(dict(
            type="add_prompt", session_id=session_id, frame_index=0, text=prompt))
        text_encoder.cpu()
        torch.cuda.empty_cache()
        t_prompt = time.perf_counter()
        if progress:
            progress(0, total)

        # The prompt is on frame 0, so forward is enough. Results are drawn as they
        # arrive and cached masks are dropped, so memory use stays flat.
        all_ids, max_objects, done, draw_time = set(), 0, 0, 0.0
        for r in predictor.handle_stream_request(dict(
                type="propagate_in_video", session_id=session_id,
                propagation_direction="forward", evict_cached_frame_outputs=True)):
            t0 = time.perf_counter()
            idx = r["frame_index"]
            frame = cv2.imread(os.path.join(folder, f"{idx}.jpg"))
            if writer is None:
                writer, codec = open_writer(out_path, out_fps, (frame.shape[1], frame.shape[0]))
            vis, ids = draw_tracks(frame, r["outputs"], prompt, idx)
            writer.write(vis)
            all_ids.update(ids)
            max_objects = max(max_objects, len(ids))
            done += 1
            draw_time += time.perf_counter() - t0
            if progress:
                progress(done, total)
        t_end = time.perf_counter()
    finally:
        if writer is not None:
            writer.release()
        if session_id is not None:
            predictor.handle_request(dict(type="close_session", session_id=session_id))
        text_encoder.cpu()
        torch.cuda.empty_cache()
        shutil.rmtree(folder, ignore_errors=True)

    return dict(
        prompt=prompt, video=os.path.basename(video_path), frames=done, fps=round(out_fps, 2),
        size=f"{frame.shape[1]}x{frame.shape[0]}",
        objects_total=len(all_ids), objects_max_per_frame=max_objects,
        ms_per_frame=round(1000 * (t_end - t_prompt - draw_time) / done, 1),
        total_seconds=round(t_end - t_start, 1),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        codec=codec, output=out_path)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to a video file")
    ap.add_argument("--prompt", default="person", help="text prompt (a short noun phrase)")
    ap.add_argument("--prompt2", default=None, help="optional second prompt, e.g. something not in the video")
    ap.add_argument("--seconds", type=float, default=10, help="length to process (0 = whole video)")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds")
    ap.add_argument("--fps", type=float, default=15, help="frames per second to process (0 = original)")
    ap.add_argument("--width", type=int, default=960, help="output width (0 = original); does not affect the network input")
    ap.add_argument("--out-dir", default="outputs", help="folder for the results")
    args = ap.parse_args()

    if not os.path.isfile(args.video):          # check before the slow model load
        raise DemoError(f"Video not found: {args.video}")
    os.makedirs(args.out_dir, exist_ok=True)
    print("[info] loading the SAM 3 video model...")
    predictor = load_video_predictor()
    try:
        for p in [args.prompt, args.prompt2]:
            if p is None:
                continue
            out = os.path.join(args.out_dir, f"sam3_{safe_name(p)}.mp4")
            s = track_video(predictor, args.video, p, out, args.width, args.fps, args.seconds, args.start)
            append_csv(os.path.join(args.out_dir, "video_metrics.csv"), s)
            print(f'[done] "{p}" -> {out}: {s["objects_total"]} distinct objects '
                  f'(max {s["objects_max_per_frame"]} in one frame), {s["frames"]} frames, '
                  f'{s["ms_per_frame"]:.0f} ms/frame, peak VRAM {s["peak_vram_gb"]:.2f} GB')
    finally:
        predictor.shutdown()


if __name__ == "__main__":
    try:
        main()
    except DemoError as e:
        raise SystemExit(f"[error] {e}")
    except torch.OutOfMemoryError:
        raise SystemExit(f"[error] {OOM_HELP}")
