"""
SAM 3 + OpenCV demo: video tracking with the SAM 3 video predictor
(detection + tracking, so every object keeps the same ID across frames).

Usage:
    python sam3_video_demo.py --video input.mp4 --prompt "person"
    python sam3_video_demo.py --video input.mp4 --prompt "person" --prompt2 "dog"

Output:
    sam3_<prompt>.mp4  each object drawn with a fixed color and ID

Recommended input: 10-20 s, 720p or lower (the paper's video setting is <= 30 s).
Use --prompt2 for something that is NOT in the video to show that the
presence head avoids false detections (it should output 0 objects).
"""
import argparse

import cv2
import numpy as np
import torch

from sam3.model_builder import build_sam3_video_predictor


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def color_for(obj_id):
    rng = np.random.default_rng(int(obj_id) * 9973 + 7)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def track(predictor, video_path, prompt):
    resp = predictor.handle_request(request=dict(type="start_session", resource_path=video_path))
    sid = resp["session_id"]

    # Add the text prompt on frame 0. During propagation the detector finds
    # new objects on each frame and the tracker carries existing ones forward.
    predictor.handle_request(request=dict(
        type="add_prompt", session_id=sid, frame_index=0, text=prompt))

    per_frame = {}
    for r in predictor.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=sid)):
        per_frame[r["frame_index"]] = r["outputs"]

    predictor.handle_request(request=dict(type="close_session", session_id=sid))
    return per_frame


def render(video_path, per_frame, prompt, out_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    all_ids = set()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = per_frame.get(idx)
        vis = frame.copy()
        n = 0
        if out is not None and len(out["out_obj_ids"]) > 0:
            ids = to_numpy(out["out_obj_ids"]).astype(int)
            masks = to_numpy(out["out_binary_masks"])
            probs = to_numpy(out["out_probs"])
            for i, oid in enumerate(ids):
                m = masks[i]
                if m.ndim == 3:
                    m = m[0]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                m = m > 0
                if not m.any():
                    continue
                n += 1
                all_ids.add(int(oid))
                c = color_for(oid)
                vis[m] = (0.5 * np.array(c) + 0.5 * vis[m]).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, c, 2)
                # Place the label using the mask itself, so we do not depend on the box format
                ys, xs = np.where(m)
                x0, y0 = xs.min(), ys.min()
                cv2.putText(vis, f"ID {oid}  {float(probs[i]):.2f}", (int(x0), max(18, int(y0) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)

        cv2.rectangle(vis, (0, 0), (w, 32), (0, 0, 0), -1)
        cv2.putText(vis, f'prompt: "{prompt}"  objects: {n}  frame: {idx}', (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(vis)
        idx += 1

    cap.release()
    writer.release()
    print(f'[done] "{prompt}" -> {out_path} ({len(all_ids)} distinct objects tracked)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to an mp4 video")
    ap.add_argument("--prompt", default="person", help="text prompt (a short noun phrase)")
    ap.add_argument("--prompt2", default=None, help="optional second prompt, e.g. something not in the video")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("The video predictor needs an NVIDIA GPU (local, or a Colab T4/L4/A100)")

    predictor = build_sam3_video_predictor(gpus_to_use=range(torch.cuda.device_count()))
    try:
        for p in [args.prompt, args.prompt2]:
            if not p:
                continue
            per_frame = track(predictor, args.video, p)
            safe = "".join(ch if ch.isalnum() else "_" for ch in p)
            render(args.video, per_frame, p, f"sam3_{safe}.mp4")
    finally:
        predictor.shutdown()


if __name__ == "__main__":
    main()
