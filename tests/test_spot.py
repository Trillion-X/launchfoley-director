#!/usr/bin/env python3
"""End-to-end pytest suite for LaunchFoley-Director (`spot.py`)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import wave
import xml.etree.ElementTree as ET

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import spot  # noqa: E402


def make_synthetic_silent_mp4(path: pathlib.Path, fps: int = 30, seconds: int = 5) -> pathlib.Path:
    """Create a real silent 5s test MP4 with UI clicks, whip-pan, hard cut, flash, and logo reveal."""
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert writer.isOpened(), "Failed to create test MP4 via OpenCV"

    total_frames = fps * seconds
    for f in range(total_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)

        # 0.4s - 1.2s: subtle UI button pulse (localized delta)
        if 12 <= f <= 20:
            cv2.rectangle(frame, (80, 120), (220, 200), (220, 220, 255), -1)
        elif 28 <= f <= 36:
            cv2.rectangle(frame, (420, 120), (560, 200), (160, 255, 190), -1)

        # 1.5s - 2.0s: fast horizontal whip-pan bar across screen (high optical flow)
        if 45 <= f < 60:
            x = int(((f - 45) / 15.0) * (w - 80))
            cv2.rectangle(frame, (x, 0), (x + 120, h), (240, 180, 60), -1)
            cv2.rectangle(frame, ((x + 220) % w, 40), (((x + 220) % w) + 90, h - 40), (80, 200, 255), -1)

        # 2.2s: Hard scene cut to bright color scene
        if 66 <= f < 105:
            frame[:, :] = (210, 80, 40)
            cv2.circle(frame, (w // 2, h // 2), 80, (255, 255, 255), -1)

        # 3.5s (frame 105-107): Camera flash frame
        if 105 <= f <= 107:
            frame[:, :] = (252, 252, 252)

        # 4.0s (frame 120+): Hero final logo reveal cut
        if f >= 120:
            frame[:, :] = (12, 16, 28)
            cv2.rectangle(frame, (170, 90), (470, 270), (255, 255, 255), -1)

        writer.write(frame)

    writer.release()
    assert path.exists() and path.stat().st_size > 1000
    return path


def make_mock_sfx_dir(sfx_dir: pathlib.Path) -> pathlib.Path:
    """Create tiny zero-copyright silent WAV placeholders across all canonical classes."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "sub_hit_deep_01.wav",
        "sub_hit_deep_02.wav",
        "boom_impact_slam_01.wav",
        "boom_impact_cut_02.wav",
        "whoosh_fast_whip_01.wav",
        "whoosh_soft_panel_01.wav",
        "riser_tension_swell_01.wav",
        "ui_click_tap_01.wav",
        "ui_click_toggle_02.wav",
        "type_tap_key_01.wav",
        "glass_ping_chime_01.wav",
        "metallic_morph_synth_01.wav",
        "camera_shutter_flash_01.wav",
    ]
    for name in names:
        p = sfx_dir / name
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x00\x00\x00\x00" * 4800)  # 0.1s silent placeholder
    return sfx_dir


def test_end_to_end_silent_mp4_to_edl_and_fcpxml(tmp_path: pathlib.Path) -> None:
    video_path = make_synthetic_silent_mp4(tmp_path / "silent_launch_demo.mp4")
    sfx_dir = make_mock_sfx_dir(tmp_path / "my_sfx")
    out_dir = tmp_path / "out"

    edl_path, fcpxml_path, edl = spot.spot_video(
        video_path=video_path,
        out_dir=out_dir,
        sfx_dir=sfx_dir,
        target_crest_db=14.4,
    )

    assert edl_path.exists()
    assert fcpxml_path.exists()
    assert edl["schema_version"] == "launchfoley.spotting_edl.v1"
    assert edl["fps"] == 30
    assert 12.0 <= edl["acoustic_summary"]["target_crest_factor_db"] <= 16.0
    assert len(edl["cues"]) >= 4
    assert len(edl["silence_pockets"]) >= 1

    # Every cue must belong to the 11 canonical classes and reference a matched local stem
    for cue in edl["cues"]:
        assert cue["sfx_class"] in spot.CLASS_TO_TRACK
        assert 0 <= cue["frame_in"] < cue["frame_out"] <= edl["total_frames"]
        assert cue["matched_sfx"]["status"] == "matched_local_stem"
        assert pathlib.Path(cue["matched_sfx"]["local_path"]).exists()

    # Verify FCPXML is valid XML v1.10 with video + audio assets, multi-lane clips, volume, and markers
    xml_text = fcpxml_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE fcpxml>" in xml_text
    root = ET.fromstring(xml_text.replace("<!DOCTYPE fcpxml>\n", ""))
    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.10"

    assets = root.findall("./resources/asset")
    assert len(assets) >= 3  # 1 video + >=2 matched SFX stems
    audio_clips = root.findall(".//spine/asset-clip/asset-clip")
    assert len(audio_clips) == len(edl["cues"])
    for ac in audio_clips:
        assert int(ac.attrib["lane"]) < 0
        vol = ac.find("adjust-volume")
        assert vol is not None and vol.attrib["amount"].endswith("dB")

    markers = root.findall(".//spine/asset-clip/marker")
    assert len(markers) == len(edl["silence_pockets"])


def test_cli_invocation_with_taxonomy_json(tmp_path: pathlib.Path) -> None:
    video_path = make_synthetic_silent_mp4(tmp_path / "cli_demo.mp4", seconds=4)
    out_dir = tmp_path / "cli_out"

    # Use real 1,979-row taxonomy if present in parent folder; otherwise construct minimal taxonomy fixture
    real_tax = REPO_ROOT.parent / "sfx-taxonomy-1979.json"
    if real_tax.exists():
        tax_path = real_tax
    else:
        tax_path = tmp_path / "taxonomy.json"
        tax_path.write_text(
            json.dumps(
                {
                    "items": [
                        {"id": f"sfx:{c}", "title": f"{c}_01.wav", "spotting_class": c, "tags": [c], "duration_s": 0.4}
                        for c in spot.CANONICAL_CLASSES
                    ]
                }
            ),
            encoding="utf-8",
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "spot.py"),
            str(video_path),
            "--library-index",
            str(tax_path),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["cues"] >= 3
    assert pathlib.Path(summary["spotting_edl"]).exists()
    assert pathlib.Path(summary["fcpxml"]).exists()


def test_repo_hygiene_mitnc_license_and_no_audio_redistribution() -> None:
    lic = REPO_ROOT / "LICENSE"
    assert lic.exists()
    txt = lic.read_text(encoding="utf-8")
    assert "MITNC-1.0" in txt and "LicenseRef-MITNC-1.0" in txt

    pyp = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "LicenseRef-MITNC-1.0"' in pyp
    assert "OSI Approved :: MIT License" not in pyp

    # Guarantee zero bundled copyrighted audio files exist in repo scaffold
    bundled_audio = [
        p for p in REPO_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in spot.AUDIO_EXTS
    ]
    assert bundled_audio == [], f"Unexpected audio files bundled in repo: {bundled_audio}"
