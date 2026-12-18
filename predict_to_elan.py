#!/usr/bin/env python
"""
Run gesture phase detection on OpenPose JSON keypoints + MP4 video(s)
and export ELAN (.eaf) annotation files with Gesture_Phase and Gesture_Unit tiers.
"""

import argparse
import glob
import json
import os
import cv2
import numpy as np
import pympi
import torch
import yaml
from torchcrf import CRF

from co_speech_gesture_detection import utils

# Mapping from OpenPose (BODY_25 or COCO-18 + 21-pt Left/Right Hands) to the 27 model joints
# Model joints 0..6: Nose(0), LShoulder(5), RShoulder(2), LElbow(6), RElbow(3), LWrist(7), RWrist(4)
OPENPOSE_BODY_IDX = [0, 5, 2, 6, 3, 7, 4]
# Model joints 7..16 (Left Hand) & 17..26 (Right Hand): Wrist, Thumb tip, Index/Middle/Ring/Pinky MCP & Tip
OPENPOSE_HAND_IDX = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]


def load_openpose_json_folder(json_dir, person_idx=0):
    """Reads per-frame OpenPose JSON files in a folder and returns an array of shape (num_frames, 27, 3)."""
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No OpenPose JSON files found in: {json_dir}")

    num_frames = len(json_files)
    keypoints_27 = np.zeros((num_frames, 27, 3), dtype=np.float32)

    for f_idx, jf in enumerate(json_files):
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        people = data.get("people", [])
        if not people or person_idx >= len(people):
            continue
        person = people[person_idx]

        pose = np.array(person.get("pose_keypoints_2d", []), dtype=np.float32).reshape(-1, 3)
        lhand = np.array(person.get("hand_left_keypoints_2d", []), dtype=np.float32).reshape(-1, 3)
        rhand = np.array(person.get("hand_right_keypoints_2d", []), dtype=np.float32).reshape(-1, 3)

        if len(pose) > max(OPENPOSE_BODY_IDX):
            keypoints_27[f_idx, 0:7, :] = pose[OPENPOSE_BODY_IDX]
        if len(lhand) == 21:
            keypoints_27[f_idx, 7:17, :] = lhand[OPENPOSE_HAND_IDX]
        if len(rhand) == 21:
            keypoints_27[f_idx, 17:27, :] = rhand[OPENPOSE_HAND_IDX]

    return keypoints_27


def create_sliding_windows(keypoints_27, history=40, time_offset=2, num_frames=18, normalize=True):
    """
    Creates normalized sliding-window sequences of shape (N, S=40, C=3, T=18, V=27, M=1),
    valid sequence lengths, and frame intervals for each window.
    """
    total_frames = keypoints_27.shape[0]
    if total_frames < num_frames:
        raise ValueError(f"Video has only {total_frames} frames; at least {num_frames} frames are required.")

    # Extract all 18-frame snippets stepped by time_offset=2
    snippets = []
    frame_intervals = []
    for start_f in range(0, total_frames - num_frames + 1, time_offset):
        end_f = start_f + num_frames
        snippet = keypoints_27[start_f:end_f, :, :]  # (T=18, V=27, C=3)
        snippet = np.transpose(snippet, (2, 0, 1))[:, :, :, np.newaxis]  # (C=3, T=18, V=27, M=1)
        snippets.append(snippet)
        frame_intervals.append((start_f, end_f))

    snippets = np.array(snippets, dtype=np.float32)  # (total_snippets, 3, 18, 27, 1)
    total_snippets = len(snippets)

    sequences = []
    lengths = []
    window_frames = []

    for idx in range(0, total_snippets, history):
        chunk = snippets[idx : idx + history].copy()
        win_chunk = frame_intervals[idx : idx + history]
        valid_len = len(chunk)

        if valid_len < history:
            pad_len = history - valid_len
            pad = np.repeat(chunk[-1:], pad_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        if normalize:
            mean_0 = chunk[:, 0, :, 0, 0].mean(axis=1, keepdims=True).reshape(-1, 1, 1, 1)
            mean_1 = chunk[:, 1, :, 0, 0].mean(axis=1, keepdims=True).reshape(-1, 1, 1, 1)
            chunk[:, 0, :, :, :] -= mean_0
            chunk[:, 1, :, :, :] -= mean_1

        sequences.append(chunk)
        lengths.append(valid_len)
        window_frames.append(win_chunk)

    return np.array(sequences, dtype=np.float32), lengths, window_frames


def export_predictions_to_elan(video_path, frame_preds, classes, out_eaf_path):
    """Writes an ELAN (.eaf) file with Gesture_Phase and merged Gesture_Unit tiers."""
    fps = 29.97
    if video_path and os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        detected_fps = cap.get(cv2.CAP_PROP_FPS)
        if detected_fps and detected_fps > 0:
            fps = detected_fps
        cap.release()

    eaf = pympi.Elan.Eaf()
    if video_path:
        eaf.add_linked_file(os.path.abspath(video_path), mimetype="video/mp4")
    eaf.add_tier("Gesture_Phase")
    eaf.add_tier("Gesture_Unit")

    # 1. Add individual phase annotations (begin, inside, end)
    n = len(frame_preds)
    i = 0
    while i < n:
        start_f, end_f, label_id = frame_preds[i]
        phase_name = classes[label_id]
        if phase_name == "outside":
            i += 1
            continue
        j = i
        while j + 1 < n and frame_preds[j + 1][2] == label_id:
            j += 1
        start_ms = int((start_f / fps) * 1000)
        end_ms = int((frame_preds[j][1] / fps) * 1000)
        if end_ms > start_ms:
            eaf.add_annotation("Gesture_Phase", start_ms, end_ms, value=phase_name)
        i = j + 1

    # 2. Add merged gesture units (any contiguous non-outside phases)
    i = 0
    while i < n:
        start_f, end_f, label_id = frame_preds[i]
        if classes[label_id] == "outside":
            i += 1
            continue
        j = i
        while j + 1 < n and classes[frame_preds[j + 1][2]] != "outside":
            j += 1
        start_ms = int((start_f / fps) * 1000)
        end_ms = int((frame_preds[j][1] / fps) * 1000)
        if end_ms > start_ms:
            eaf.add_annotation("Gesture_Unit", start_ms, end_ms, value="gesture")
        i = j + 1

    os.makedirs(os.path.dirname(os.path.abspath(out_eaf_path)), exist_ok=True)
    eaf.to_file(out_eaf_path)
    print(f"Saved ELAN file ({fps:.2f} FPS) to: {out_eaf_path}")


def load_trained_models(config_path, model_ckpt, crf_ckpt=None, device=None):
    """Loads the ST-GCN + Sequence Labeler model (and optional CRF decoder)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    GCNModel = utils.import_class(cfg["model"])
    gcn = GCNModel(**cfg["model_args"])
    gcn = utils.reinitialize_classification_layer(gcn, num_classes=cfg["labeler_args"]["num_classes"])

    LabelerClass = utils.import_class(cfg["labeler"].format(cfg["labeler_args"]["labeler_name"]))
    labeler_args = dict(cfg["labeler_args"])
    labeler_args["gcns_model"] = gcn
    model = LabelerClass(**labeler_args).to(device)
    model.load_state_dict(torch.load(model_ckpt, map_location=device))
    model.eval()

    classes = cfg["labeler_args"]["classes"]
    crf = None
    if cfg["labeler_args"].get("training_seq") == "crf":
        if crf_ckpt is None:
            candidate = model_ckpt[:-3] + "-crf.pt" if model_ckpt.endswith(".pt") else model_ckpt + "-crf.pt"
            if os.path.exists(candidate):
                crf_ckpt = candidate
        if crf_ckpt and os.path.exists(crf_ckpt):
            crf = CRF(num_tags=len(classes), batch_first=True).to(device)
            crf.load_state_dict(torch.load(crf_ckpt, map_location=device))
            crf.eval()

    return model, crf, classes, cfg, device


def predict_video_to_elan(model, crf, classes, cfg, device, video_path, openpose_json_dir, out_eaf_path, person_idx=0):
    """Runs sliding-window inference on a single video's OpenPose JSONs and saves an ELAN (.eaf) file."""
    max_seq_len = cfg["labeler_args"]["max_seq_len"]
    kp27 = load_openpose_json_folder(openpose_json_dir, person_idx=person_idx)
    sequences, lengths, window_frames = create_sliding_windows(kp27, history=max_seq_len)

    frame_preds = []
    with torch.no_grad():
        for seq, valid_len, win_list in zip(sequences, lengths, window_frames):
            x = torch.tensor(seq, dtype=torch.float32, device=device).unsqueeze(0)
            len_tensor = torch.tensor([valid_len], dtype=torch.long)
            dummy_y = torch.zeros((1, max_seq_len), dtype=torch.long, device=device)
            logits = model(x, dummy_y, eval=False, lengths=len_tensor)

            if crf is not None:
                mask = torch.arange(max_seq_len, device=device).unsqueeze(0) < valid_len
                pred_tags = crf.decode(logits, mask)[0]
            else:
                pred_tags = torch.argmax(logits, dim=-1)[0, :valid_len].cpu().tolist()

            for (sf, ef), tag in zip(win_list, pred_tags[:valid_len]):
                frame_preds.append((sf, ef, int(tag)))

    export_predictions_to_elan(video_path, frame_preds, classes, out_eaf_path)


def main():
    parser = argparse.ArgumentParser(description="Export ELAN (.eaf) gesture annotations from OpenPose JSONs + MP4.")
    parser.add_argument("--config", default="co_speech_gesture_detection/config/train_config.yaml", help="Path to config YAML")
    parser.add_argument("--model-ckpt", required=True, help="Path to trained sequence labeler .pt checkpoint")
    parser.add_argument("--crf-ckpt", default=None, help="Path to trained CRF -crf.pt checkpoint (auto-detected if omitted)")
    parser.add_argument("--video", required=True, nargs="+", help="Path(s) to MP4 video file(s)")
    parser.add_argument("--openpose-dir", required=True, nargs="+", help="Path(s) to OpenPose JSON directory for each video")
    parser.add_argument("--output-eaf", required=True, nargs="+", help="Output path(s) for ELAN .eaf file(s)")
    parser.add_argument("--person-idx", type=int, default=0, help="Person index in OpenPose JSON people list (default: 0)")
    args = parser.parse_args()

    if not (len(args.video) == len(args.openpose_dir) == len(args.output_eaf)):
        raise ValueError("--video, --openpose-dir, and --output-eaf must have the same number of arguments.")

    model, crf, classes, cfg, device = load_trained_models(args.config, args.model_ckpt, args.crf_ckpt)

    for vid_path, json_dir, eaf_out in zip(args.video, args.openpose_dir, args.output_eaf):
        predict_video_to_elan(
            model, crf, classes, cfg, device, vid_path, json_dir, eaf_out, person_idx=args.person_idx
        )


if __name__ == "__main__":
    main()
