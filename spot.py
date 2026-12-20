#!/usr/bin/env python3
"""
LaunchFoley-Director — Silent MP4 Spotting & FCPXML Timeline Generator
======================================================================
Takes any silent MP4 -> extracts scene cuts, dense optical flow, luminance
flashes, and UI micro-deltas -> generates a frame-exact multi-track JSON
Spotting EDL (`spotting-edl.json`) calibrated to punchy launch-video acoustics
(crest_factor 12-16 dB, pre-hit silence pockets, climax risers, stereo pan)
-> matches cues against the editor's own SFX library (folder or taxonomy JSON)
-> exports an editable multi-lane Final Cut Pro XML v1.10 (`timeline.fcpxml`).

Pure placement & cue structure ONLY — NEVER bundles or redistributes audio.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import pathlib
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np

CANONICAL_CLASSES = [
    "sub_hit",
    "boom_impact",
    "whoosh_fast",
    "whoosh_soft",
    "riser",
    "ui_click",
    "type_tap",
    "glass_ping",
    "metallic_morph",
    "camera_shutter",
    "silence_drop",
]

CLASS_TO_TRACK = {
    "sub_hit": "sub_bass",
    "boom_impact": "impacts",
    "whoosh_fast": "whooshes_transitions",
    "whoosh_soft": "whooshes_transitions",
    "riser": "risers_tension",
    "ui_click": "ui_micro",
    "type_tap": "ui_micro",
    "glass_ping": "ui_micro",
    "metallic_morph": "foley_texture",
    "camera_shutter": "foley_texture",
    "silence_drop": "silence_pockets",
}

TRACK_TO_FCPXML_LANE = {
    "sub_bass": -1,
    "impacts": -2,
    "whooshes_transitions": -3,
    "risers_tension": -4,
    "ui_micro": -5,
    "foley_texture": -6,
}

AUDIO_EXTS = {".wav", ".mp3", ".aif", ".aiff", ".flac", ".m4a", ".ogg"}

FILENAME_CLASS_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("camera_shutter", re.compile(r"(shutter|camera|flash|snap|photo|lens)", re.I)),
    ("riser", re.compile(r"(riser|rise|swell|buildup|tension|sweep|uplift)", re.I)),
    ("silence_drop", re.compile(r"(silence|downlift|vacuum|drop_out|ambien|pause|breath)", re.I)),
    ("type_tap", re.compile(r"(key|type|keyboard|clack|typing)", re.I)),
    ("sub_hit", re.compile(r"(sub|808|low_hit|deep_hit|bass_drop|rumble)", re.I)),
    ("whoosh_soft", re.compile(r"(whoosh_soft|soft_whoosh|air|breeze|glide|panel|open|sheet)", re.I)),
    ("whoosh_fast", re.compile(r"(whoosh|woosh|swish|whip|swipe|zip|zoom|transition)", re.I)),
    ("boom_impact", re.compile(r"(boom|impact|slam|punch|thud|hit|crash|knock|stomp)", re.I)),
    ("glass_ping", re.compile(r"(glass|ping|chime|bell|ding|tink|sparkle|magic|success|sting)", re.I)),
    ("metallic_morph", re.compile(r"(metal|morph|glitch|warp|synth|ceramic|data|tech|servo|error)", re.I)),
    ("ui_click", re.compile(r"(click|tap|toggle|switch|button|ui|tick|pop|blip|beep)", re.I)),
]


def classify_filename(name: str) -> str:
    for cls_name, pat in FILENAME_CLASS_RULES:
        if pat.search(name):
            return cls_name
    return "ui_click"


def analyze_video_motion(video_path: pathlib.Path, analysis_width: int = 320) -> dict[str, Any]:
    """Extract frame-accurate scene cuts, optical flow, flashes, and UI micro-deltas from any MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps = int(round(raw_fps)) if raw_fps > 1.0 else 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

    flow_mags: list[float] = []
    flow_dirs: list[str] = []
    centroids_x: list[float] = []
    luma_deltas: list[float] = []
    pixel_deltas: list[float] = []
    luma_means: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    hist_diffs: list[float] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        scale = analysis_width / max(1, frame.shape[1])
        small = cv2.resize(frame, (analysis_width, max(16, int(round(frame.shape[0] * scale)))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        mean_luma = float(gray.mean()) / 255.0
        luma_means.append(mean_luma)

        if prev_gray is None:
            flow_mags.append(0.0)
            flow_dirs.append("static")
            centroids_x.append(0.5)
            luma_deltas.append(0.0)
            pixel_deltas.append(0.0)
            hist_diffs.append(0.0)
        else:
            diff = cv2.absdiff(gray, prev_gray)
            p_delta = float(diff.mean()) / 255.0
            l_delta = abs(mean_luma - luma_means[-2])
            h_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))

            # Optical flow (Farneback on downscaled gray for fast Apple Silicon throughput)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            mean_mag = float(np.percentile(mag, 90))
            mean_dx = float(flow[..., 0].mean())
            mean_dy = float(flow[..., 1].mean())
            if mean_mag < 0.8:
                direction = "static"
            elif abs(mean_dx) >= abs(mean_dy):
                direction = "left_to_right" if mean_dx > 0 else "right_to_left"
            else:
                direction = "vertical_down" if mean_dy > 0 else "vertical_up"

            # Horizontal centroid of motion for stereo panning
            weights = np.where(diff > 18, diff.astype(np.float32), 0.0)
            total_w = float(weights.sum())
            if total_w > 1e-3:
                xs = np.arange(gray.shape[1], dtype=np.float32) / max(1, gray.shape[1] - 1)
                cx = float((weights.sum(axis=0) * xs).sum() / total_w)
            else:
                cx = 0.5

            flow_mags.append(mean_mag)
            flow_dirs.append(direction)
            centroids_x.append(round(cx, 3))
            luma_deltas.append(round(l_delta, 4))
            pixel_deltas.append(round(p_delta, 4))
            hist_diffs.append(round(h_diff, 4))

        prev_gray = gray
        prev_hist = hist
        frame_idx += 1

    cap.release()
    total_frames = max(1, frame_idx)
    duration_s = round(total_frames / fps, 4)

    # Detect scene cuts, flash frames, fast flow windows, and UI micro-deltas
    scene_cuts: list[dict[str, Any]] = []
    visual_events: list[dict[str, Any]] = []
    peak_flow_windows: list[dict[str, Any]] = []

    min_cut_gap = max(4, int(round(fps * 0.25)))
    last_cut_f = -min_cut_gap
    last_event_f = -max(3, int(round(fps * 0.12)))

    cut_id = 1
    ev_id = 1

    flow_arr = np.array(flow_mags, dtype=np.float32)
    mean_flow = float(flow_arr.mean()) if len(flow_arr) else 0.0
    p95_flow = float(np.percentile(flow_arr, 95)) if len(flow_arr) else 0.0
    flow_thresh = max(3.5, p95_flow * 0.72)

    for f in range(1, total_frames):
        t_s = round(f / fps, 4)
        hd = hist_diffs[f]
        ld = luma_deltas[f]
        pd = pixel_deltas[f]
        fm = flow_mags[f]
        cx = centroids_x[f]

        # 1. Flash frame (sharp bright spike)
        if ld >= 0.30 and luma_means[f] >= 0.78 and (f - last_cut_f) >= min_cut_gap:
            scene_cuts.append(
                {
                    "cut_id": f"cut_{cut_id:02d}",
                    "frame": f,
                    "time_s": t_s,
                    "cut_type": "flash_frame",
                    "delta_luma": round(ld, 2),
                    "flow_spike": round(fm, 1),
                }
            )
            cut_id += 1
            last_cut_f = f
            f_out = min(total_frames, f + max(2, int(round(0.20 * fps))))
            visual_events.append(
                {
                    "event_id": f"ev_{ev_id:02d}",
                    "frame_in": f,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": round((f_out - f) / fps, 4),
                    "event_type": "flash_frame",
                    "velocity": 0.92,
                    "screen_x_norm": 0.5,
                    "importance": "hero",
                }
            )
            ev_id += 1
            last_event_f = f
            continue

        # 2. Hard scene cut (histogram jump or large full-frame delta)
        if (hd >= 0.28 or pd >= 0.18) and (f - last_cut_f) >= min_cut_gap:
            is_final_quarter = f >= int(total_frames * 0.72)
            ev_type = "logo_reveal" if is_final_quarter else "hard_cut"
            scene_cuts.append(
                {
                    "cut_id": f"cut_{cut_id:02d}",
                    "frame": f,
                    "time_s": t_s,
                    "cut_type": ev_type,
                    "delta_luma": round(max(ld, pd), 2),
                    "flow_spike": round(fm, 1),
                }
            )
            cut_id += 1
            last_cut_f = f
            dur_s = 1.1 if ev_type == "logo_reveal" else 0.45
            f_out = min(total_frames, max(f + 1, int(round((t_s + dur_s) * fps))))
            visual_events.append(
                {
                    "event_id": f"ev_{ev_id:02d}",
                    "frame_in": f,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": round((f_out - f) / fps, 4),
                    "event_type": ev_type,
                    "velocity": round(min(1.0, max(0.7, pd * 3.0)), 2),
                    "screen_x_norm": 0.5,
                    "importance": "hero",
                }
            )
            ev_id += 1
            last_event_f = f
            continue

        # 3. High optical-flow whip-pan / transition
        if fm >= flow_thresh and (f - last_event_f) >= max(4, int(round(fps * 0.30))):
            dur_s = 0.35
            f_out = min(total_frames, max(f + 1, int(round((t_s + dur_s) * fps))))
            peak_flow_windows.append(
                {
                    "start_s": t_s,
                    "end_s": round(f_out / fps, 4),
                    "direction": flow_dirs[f],
                    "magnitude_px": round(fm, 1),
                }
            )
            visual_events.append(
                {
                    "event_id": f"ev_{ev_id:02d}",
                    "frame_in": f,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": round((f_out - f) / fps, 4),
                    "event_type": "whip_pan" if fm >= flow_thresh * 1.25 else "panel_open",
                    "velocity": round(min(1.0, fm / max(10.0, p95_flow)), 2),
                    "screen_x_norm": cx,
                    "importance": "transition",
                }
            )
            ev_id += 1
            last_event_f = f
            continue

        # 4. Crisp localized UI micro-delta (small pixel change, low global flow)
        if 0.012 <= pd < 0.14 and fm < flow_thresh and (f - last_event_f) >= max(3, int(round(fps * 0.18))):
            f_out = min(total_frames, max(f + 1, int(round((t_s + 0.12) * fps))))
            visual_events.append(
                {
                    "event_id": f"ev_{ev_id:02d}",
                    "frame_in": f,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": round((f_out - f) / fps, 4),
                    "event_type": "button_press",
                    "velocity": round(min(0.65, pd * 5.0), 2),
                    "screen_x_norm": cx,
                    "importance": "micro",
                }
            )
            ev_id += 1
            last_event_f = f

    # Ensure even a minimal clip has at least opening & climax anchor events
    if not visual_events:
        mid_f = max(1, total_frames // 2)
        visual_events.append(
            {
                "event_id": "ev_01",
                "frame_in": mid_f,
                "frame_out": min(total_frames, mid_f + max(2, fps // 2)),
                "time_s": round(mid_f / fps, 4),
                "duration_s": round(min(total_frames - mid_f, max(2, fps // 2)) / fps, 4),
                "event_type": "logo_reveal",
                "velocity": 0.75,
                "screen_x_norm": 0.5,
                "importance": "hero",
            }
        )

    return {
        "clip_id": video_path.stem,
        "source_video": str(video_path.resolve()),
        "clip_metadata": {
            "fps": fps,
            "duration_s": duration_s,
            "total_frames": total_frames,
            "resolution": f"{width}x{height}",
            "pacing_archetype": "auto_analyzed_launch_clip",
            "target_crest_factor_db": 14.2,
        },
        "optical_flow_summary": {
            "mean_flow_px_per_frame": round(mean_flow, 2),
            "p95_flow_px_per_frame": round(p95_flow, 2),
            "peak_flow_windows": peak_flow_windows[:12],
        },
        "scene_cuts": scene_cuts,
        "visual_event_timeline": visual_events,
        "available_sfx_classes": CANONICAL_CLASSES,
    }


def spot_timeline_deterministic(analysis: dict[str, Any], target_crest_db: float = 14.2) -> dict[str, Any]:
    """Calibrated LaunchFoley spotting director (crest_factor 12-16 dB + pre-hit silence pockets)."""
    meta = analysis["clip_metadata"]
    fps = int(meta["fps"])
    duration_s = float(meta["duration_s"])
    total_frames = int(meta["total_frames"])
    crest_db = max(12.0, min(16.0, round(float(target_crest_db), 2)))

    cues: list[dict[str, Any]] = []
    silence_pockets: list[dict[str, Any]] = []
    cue_num = 1
    riser_placed = False

    events = analysis.get("visual_event_timeline", [])
    for idx, ev in enumerate(events):
        ev_type = ev["event_type"]
        f_in = int(ev["frame_in"])
        f_out = min(total_frames, max(f_in + 1, int(ev["frame_out"])))
        t_s = round(f_in / fps, 4)
        dur_s = round((f_out - f_in) / fps, 4)
        cx = float(ev.get("screen_x_norm", 0.5))
        pan = round((cx - 0.5) * 0.8, 2)

        if ev_type == "logo_reveal":
            pre_ms = 110
            if t_s >= 0.25:
                p_in = max(0, int(round((t_s - pre_ms / 1000.0) * fps)))
                if f_in > p_in:
                    silence_pockets.append(
                        {
                            "frame_in": p_in,
                            "frame_out": f_in,
                            "start_s": round(p_in / fps, 4),
                            "end_s": t_s,
                            "duration_ms": int(round(((f_in - p_in) / fps) * 1000)),
                            "purpose": f"pre_hit_contrast_before_{ev['event_id']}",
                        }
                    )
            if not riser_placed and t_s >= 1.0:
                r_end = max(0.1, t_s - pre_ms / 1000.0)
                r_dur = min(1.8, r_end)
                r_fin = max(0, int(round((r_end - r_dur) * fps)))
                r_fout = max(r_fin + 1, int(round(r_end * fps)))
                cues.append(
                    {
                        "cue_id": f"cue_{cue_num:03d}",
                        "track": CLASS_TO_TRACK["riser"],
                        "sfx_class": "riser",
                        "frame_in": r_fin,
                        "frame_out": r_fout,
                        "time_s": round(r_fin / fps, 4),
                        "duration_s": round((r_fout - r_fin) / fps, 4),
                        "gain_db": -8.5,
                        "pan": 0.0,
                        "pre_hit_silence_ms": 0,
                        "visual_anchor_id": ev["event_id"],
                        "layer_role": "lead_in",
                        "search_tags": ["riser", "swell", "climax"],
                    }
                )
                cue_num += 1
                riser_placed = True

            # Sub hit + glass ping settle stack
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK["sub_hit"],
                    "sfx_class": "sub_hit",
                    "frame_in": f_in,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": dur_s,
                    "gain_db": -1.5,
                    "pan": 0.0,
                    "pre_hit_silence_ms": pre_ms,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "primary",
                    "search_tags": ["sub", "deep", "logo", "hit"],
                }
            )
            cue_num += 1
            gp_in = min(total_frames - 1, f_in + max(1, int(round(0.05 * fps))))
            gp_out = min(total_frames, max(gp_in + 1, int(round((gp_in / fps + 0.65) * fps))))
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK["glass_ping"],
                    "sfx_class": "glass_ping",
                    "frame_in": gp_in,
                    "frame_out": gp_out,
                    "time_s": round(gp_in / fps, 4),
                    "duration_s": round((gp_out - gp_in) / fps, 4),
                    "gain_db": -7.5,
                    "pan": 0.0,
                    "pre_hit_silence_ms": 0,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "release",
                    "search_tags": ["glass", "chime", "logo", "sting"],
                }
            )
            cue_num += 1

        elif ev_type == "hard_cut":
            pre_ms = 80
            if t_s >= 0.20:
                p_in = max(0, int(round((t_s - pre_ms / 1000.0) * fps)))
                if f_in > p_in:
                    silence_pockets.append(
                        {
                            "frame_in": p_in,
                            "frame_out": f_in,
                            "start_s": round(p_in / fps, 4),
                            "end_s": t_s,
                            "duration_ms": int(round(((f_in - p_in) / fps) * 1000)),
                            "purpose": f"pre_hit_contrast_before_{ev['event_id']}",
                        }
                    )
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK["boom_impact"],
                    "sfx_class": "boom_impact",
                    "frame_in": f_in,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": dur_s,
                    "gain_db": -2.0,
                    "pan": 0.0,
                    "pre_hit_silence_ms": pre_ms,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "primary",
                    "search_tags": ["impact", "boom", "hit", "cut"],
                }
            )
            cue_num += 1

        elif ev_type == "flash_frame":
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK["camera_shutter"],
                    "sfx_class": "camera_shutter",
                    "frame_in": f_in,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": dur_s,
                    "gain_db": -6.0,
                    "pan": 0.0,
                    "pre_hit_silence_ms": 0,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "primary",
                    "search_tags": ["shutter", "camera", "flash"],
                }
            )
            cue_num += 1

        elif ev_type in {"whip_pan", "panel_open"}:
            cls = "whoosh_fast" if ev_type == "whip_pan" else "whoosh_soft"
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK[cls],
                    "sfx_class": cls,
                    "frame_in": f_in,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": dur_s,
                    "gain_db": -6.5 if cls == "whoosh_fast" else -10.5,
                    "pan": pan,
                    "pre_hit_silence_ms": 0,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "primary",
                    "search_tags": ["whoosh", "fast" if cls == "whoosh_fast" else "soft", "transition"],
                }
            )
            cue_num += 1

        else:
            # Crisp UI micro-interaction
            cls = "type_tap" if (idx % 3 == 2) else "ui_click"
            cues.append(
                {
                    "cue_id": f"cue_{cue_num:03d}",
                    "track": CLASS_TO_TRACK[cls],
                    "sfx_class": cls,
                    "frame_in": f_in,
                    "frame_out": f_out,
                    "time_s": t_s,
                    "duration_s": dur_s,
                    "gain_db": -9.0 if cls == "ui_click" else -10.5,
                    "pan": pan,
                    "pre_hit_silence_ms": 0,
                    "visual_anchor_id": ev["event_id"],
                    "layer_role": "primary",
                    "search_tags": ["click", "tap", "ui"] if cls == "ui_click" else ["key", "tap", "typing"],
                }
            )
            cue_num += 1

    cues.sort(key=lambda c: (c["frame_in"], c["track"], c["cue_id"]))
    for i, c in enumerate(cues, start=1):
        c["cue_id"] = f"cue_{i:03d}"

    onset_density = round(len(cues) / max(duration_s, 0.1), 2)
    covered_s = sum(c["duration_s"] for c in cues if c["sfx_class"] != "silence_drop")
    negative_space_ratio = round(max(0.18, min(0.85, 1.0 - (covered_s / (duration_s * 1.8)))), 2)

    return {
        "schema_version": "launchfoley.spotting_edl.v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "clip_id": analysis["clip_id"],
        "source_video": analysis.get("source_video"),
        "fps": fps,
        "duration_s": duration_s,
        "total_frames": total_frames,
        "resolution": meta["resolution"],
        "director_backend": "calibrated_deterministic_v1",
        "acoustic_summary": {
            "target_crest_factor_db": crest_db,
            "onset_density_per_sec": onset_density,
            "pre_hit_silence_pockets_count": len(silence_pockets),
            "negative_space_ratio": negative_space_ratio,
        },
        "silence_pockets": silence_pockets,
        "cues": cues,
    }


def load_sfx_library(
    library_index: pathlib.Path | None = None,
    sfx_dir: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Load editor-owned SFX metadata from either a taxonomy JSON or a local audio folder."""
    items: list[dict[str, Any]] = []

    if library_index is not None:
        raw = json.loads(library_index.read_text(encoding="utf-8"))
        for entry in raw.get("items", []):
            if entry.get("is_composite_stem"):
                continue
            items.append(
                {
                    "id": entry["id"],
                    "title": entry["title"],
                    "spotting_class": entry["spotting_class"],
                    "tags": entry.get("tags") or [],
                    "duration_s": entry.get("duration_s"),
                    "local_path": entry.get("local_path"),
                }
            )

    if sfx_dir is not None and sfx_dir.exists():
        for p in sorted(sfx_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                cls = classify_filename(f"{p.parent.name}_{p.stem}")
                toks = sorted(set(re.findall(r"[a-z]{3,}", f"{p.parent.name} {p.stem}".lower())))
                items.append(
                    {
                        "id": f"local:{p.stem}",
                        "title": p.name,
                        "spotting_class": cls,
                        "tags": toks,
                        "duration_s": None,
                        "local_path": str(p.resolve()),
                    }
                )

    return items


def match_cues_to_library(edl: dict[str, Any], library: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach matched editor SFX stems to every cue using class, tags, duration & anti-repetition."""
    by_class: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in library:
        by_class[item["spotting_class"]].append(item)

    use_counts: collections.Counter[str] = collections.Counter()
    last_used_for_class: dict[str, str] = {}

    for cue in edl["cues"]:
        cls = cue["sfx_class"]
        candidates = by_class.get(cls) or library
        if not candidates:
            cue["matched_sfx"] = {
                "id": f"placeholder:{cls}",
                "title": f"{cls}.wav",
                "local_path": None,
                "match_score": 0.0,
                "status": "unmatched_placeholder",
            }
            continue

        cue_tags = set(cue.get("search_tags") or [])
        target_dur = float(cue["duration_s"])

        def score(cand: dict[str, Any]) -> float:
            c_tags = set(cand.get("tags") or [])
            overlap = len(cue_tags & c_tags)
            dur = cand.get("duration_s")
            dur_pen = abs(float(dur) - target_dur) * 0.5 if isinstance(dur, (int, float)) else 0.25
            repeat_pen = 3.0 if last_used_for_class.get(cls) == cand["id"] else 0.0
            usage_pen = use_counts[cand["id"]] * 0.65
            return (2.0 + overlap * 1.1) - dur_pen - repeat_pen - usage_pen

        best = max(candidates, key=score)
        use_counts[best["id"]] += 1
        last_used_for_class[cls] = best["id"]

        cue["matched_sfx"] = {
            "id": best["id"],
            "title": best["title"],
            "local_path": best.get("local_path"),
            "match_score": round(score(best), 3),
            "status": "matched_local_stem" if best.get("local_path") else "matched_taxonomy_ref",
        }

    return edl


def _fcpxml_time(frames: int, fps: int) -> str:
    return f"{int(frames)}/{int(fps)}s"


def _file_uri(path_str: str | None, fallback_name: str) -> str:
    if path_str:
        p = pathlib.Path(path_str).resolve()
        return p.as_uri()
    safe = urllib.parse.quote(fallback_name)
    return f"file:///SFX_LIBRARY/{safe}"


def export_fcpxml(edl: dict[str, Any], out_path: pathlib.Path) -> pathlib.Path:
    """Export a valid multi-lane Final Cut Pro XML v1.10 timeline referencing matched SFX stems."""
    fps = int(edl["fps"])
    total_frames = int(edl["total_frames"])
    res_parts = str(edl.get("resolution", "1920x1080")).split("x")
    width = int(res_parts[0]) if len(res_parts) == 2 else 1920
    height = int(res_parts[1]) if len(res_parts) == 2 else 1080

    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")

    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{height}p{fps}",
        frameDuration=f"1/{fps}s",
        width=str(width),
        height=str(height),
    )

    # Primary silent video asset
    video_asset = ET.SubElement(
        resources,
        "asset",
        id="r2",
        name=edl["clip_id"],
        start="0s",
        duration=_fcpxml_time(total_frames, fps),
        hasVideo="1",
        format="r1",
        hasAudio="0",
    )
    ET.SubElement(
        video_asset,
        "media-rep",
        kind="original-media",
        src=_file_uri(edl.get("source_video"), f"{edl['clip_id']}.mp4"),
    )

    # Unique SFX stem assets
    stem_asset_ids: dict[str, str] = {}
    next_r = 3
    for cue in edl["cues"]:
        m = cue.get("matched_sfx") or {}
        key = m.get("local_path") or m.get("id") or cue["sfx_class"]
        if key not in stem_asset_ids:
            rid = f"r{next_r}"
            next_r += 1
            stem_asset_ids[key] = rid
            stem_dur_f = max(1, int(round(max(float(cue["duration_s"]), 0.5) * fps)))
            a = ET.SubElement(
                resources,
                "asset",
                id=rid,
                name=m.get("title") or f"{cue['sfx_class']}.wav",
                start="0s",
                duration=_fcpxml_time(stem_dur_f, fps),
                hasVideo="0",
                hasAudio="1",
                audioSources="1",
                audioChannels="2",
                audioRate="48000",
            )
            ET.SubElement(
                a,
                "media-rep",
                kind="original-media",
                src=_file_uri(m.get("local_path"), m.get("title") or f"{cue['sfx_class']}.wav"),
            )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="LaunchFoley-Director")
    project = ET.SubElement(event, "project", name=f"{edl['clip_id']}_spotted")
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=_fcpxml_time(total_frames, fps),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(sequence, "spine")

    video_clip = ET.SubElement(
        spine,
        "asset-clip",
        ref="r2",
        offset="0s",
        name=edl["clip_id"],
        start="0s",
        duration=_fcpxml_time(total_frames, fps),
        format="r1",
    )

    # Attach pre-hit silence pocket markers directly on the primary video clip
    for pocket in edl.get("silence_pockets", []):
        p_dur_f = max(1, int(pocket["frame_out"]) - int(pocket["frame_in"]))
        ET.SubElement(
            video_clip,
            "marker",
            start=_fcpxml_time(int(pocket["frame_in"]), fps),
            duration=_fcpxml_time(p_dur_f, fps),
            value=f"SILENCE_POCKET ({pocket['duration_ms']}ms): {pocket['purpose']}",
        )

    # Attach multi-lane audio stems
    for cue in edl["cues"]:
        m = cue.get("matched_sfx") or {}
        key = m.get("local_path") or m.get("id") or cue["sfx_class"]
        rid = stem_asset_ids[key]
        lane = TRACK_TO_FCPXML_LANE.get(cue["track"], -5)
        dur_f = max(1, int(cue["frame_out"]) - int(cue["frame_in"]))
        clip = ET.SubElement(
            video_clip,
            "asset-clip",
            ref=rid,
            lane=str(lane),
            offset=_fcpxml_time(int(cue["frame_in"]), fps),
            name=f"[{cue['sfx_class']}] {m.get('title', cue['cue_id'])}",
            start="0s",
            duration=_fcpxml_time(dur_f, fps),
            audioRole=f"effects.{cue['track']}",
        )
        ET.SubElement(clip, "adjust-volume", amount=f"{float(cue['gain_db']):.1f}dB")

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    out_path.write_text(full_xml, encoding="utf-8")
    return out_path


def spot_video(
    video_path: pathlib.Path,
    out_dir: pathlib.Path,
    library_index: pathlib.Path | None = None,
    sfx_dir: pathlib.Path | None = None,
    target_crest_db: float = 14.2,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, Any]]:
    """End-to-end pipeline: silent MP4 -> spotting-edl.json + timeline.fcpxml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_video_motion(video_path)
    edl = spot_timeline_deterministic(analysis, target_crest_db=target_crest_db)
    library = load_sfx_library(library_index=library_index, sfx_dir=sfx_dir)
    edl = match_cues_to_library(edl, library)

    edl_path = out_dir / "spotting-edl.json"
    fcpxml_path = out_dir / "timeline.fcpxml"
    edl_path.write_text(json.dumps(edl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    export_fcpxml(edl, fcpxml_path)
    return edl_path, fcpxml_path, edl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LaunchFoley-Director: spot any silent MP4 -> spotting-edl.json + editable FCPXML."
    )
    parser.add_argument("video", type=pathlib.Path, help="Input silent MP4 video file")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./launchfoley_out"))
    parser.add_argument("--library-index", type=pathlib.Path, default=None, help="Path to sfx-taxonomy-*.json")
    parser.add_argument("--sfx-dir", type=pathlib.Path, default=None, help="Directory of your licensed SFX stems")
    parser.add_argument("--target-crest-db", type=float, default=14.2, help="Target crest factor in [12.0, 16.0] dB")
    args = parser.parse_args(argv)

    edl_path, fcpxml_path, edl = spot_video(
        video_path=args.video,
        out_dir=args.out_dir,
        library_index=args.library_index,
        sfx_dir=args.sfx_dir,
        target_crest_db=args.target_crest_db,
    )
    print(
        json.dumps(
            {
                "spotting_edl": str(edl_path),
                "fcpxml": str(fcpxml_path),
                "fps": edl["fps"],
                "duration_s": edl["duration_s"],
                "cues": len(edl["cues"]),
                "silence_pockets": len(edl["silence_pockets"]),
                "target_crest_factor_db": edl["acoustic_summary"]["target_crest_factor_db"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
