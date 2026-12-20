# LaunchFoley-Director

**Frame-accurate sound spotting & SFX placement for product launch videos and 60fps UI motion reels.**

> **Pure Placement & Cue Structure — Bring Your Own SFX Library.**
> LaunchFoley-Director learns **where** to place **what** class of sound effect, at what gain, stereo pan, and pre-hit silence pocket from an editor's own licensed library. It **never** bundles, trains on raw waveforms of, or redistributes copyrighted audio.

---

## Why LaunchFoley-Director?

Most launch videos and UI demos fail acoustically for the same three reasons:
1. **Wall-of-sound mud** (low dynamic crest factor) instead of punchy, high-contrast transients (`12–16 dB` crest factor).
2. **Missing pre-hit silence pockets** — hero impacts and logo reveals only feel massive when the `50–160 ms` right before the hit drops cleanly out of the way.
3. **Robotic repetition** — firing the exact same click or whoosh sample twice in a row instead of round-robin rotating across a tagged library.

LaunchFoley-Director analyzes any silent MP4, predicts a frame-exact multi-track JSON Spotting EDL (`spotting-edl.json`), matches every cue against your local SFX library or taxonomy index, and exports a ready-to-edit **Final Cut Pro XML v1.10 (`timeline.fcpxml`)** timeline that drops straight into **DaVinci Resolve, Final Cut Pro, or Premiere Pro**.

---

## 11 Canonical Spotting Classes

| Class | Track Lane | Role |
|---|---|---|
| `sub_hit` | `sub_bass` (`lane="-1"`) | Centered sub-bass anchor for hero landings & logo reveals |
| `boom_impact` | `impacts` (`lane="-2"`) | Full-spectrum cut/slam impact paired with pre-hit silence pocket |
| `whoosh_fast` | `whooshes_transitions` (`lane="-3"`) | High-velocity whip-pan, fast zoom, kinetic swipe |
| `whoosh_soft` | `whooshes_transitions` (`lane="-3"`) | Airy panel open, soft UI sheet glide, gentle parallax |
| `riser` | `risers_tension` (`lane="-4"`) | Climax lead-in swell aligned to end on the reveal frame |
| `ui_click` | `ui_micro` (`lane="-5"`) | Crisp button tap, toggle flip, badge pop, counter tick |
| `type_tap` | `ui_micro` (`lane="-5"`) | Mechanical keyboard burst, prompt entry, character reveal |
| `glass_ping` | `ui_micro` (`lane="-5"`) | Crystalline chime, bell, success sparkle, title settle |
| `metallic_morph` | `foley_texture` (`lane="-6"`) | Ceramic/metallic morph, shader warp, glitch, data burst |
| `camera_shutter` | `foley_texture` (`lane="-6"`) | Optical shutter snap, flash frame, freeze-frame capture |
| `silence_drop` | `silence_pockets` (markers) | Deliberate negative-space pocket / beat drop vacuum |

---

## Benchmarks (Apple M5 Max 128 GB)

### 1. MLX LoRA Spotting Director Smoke Test (`Qwen/Qwen3-8B`, `mlx_lm 0.31.3`)

Trained on the 1,200-clip (`1,020 train / 120 valid / 60 test`, `21,783 cues`, `4,083 pre-hit silence pockets`) LaunchFoley spotting corpus with prompt masking (`rank=16`, `scale=32.0`, `num_layers=16`, `batch_size=1`, `grad_checkpoint=true`, `max_seq_length=6144`):

| Metric | Value |
|---|---|
| Trainable Parameters | `19.399M / 8,190.735M` (`0.237%`) |
| Validation Loss (`Iter 1 -> 5 -> 10`) | `0.561 -> 0.235 -> 0.200` (**-64.35%**) |
| Train Loss (`Iter 1 -> 10`, min at Iter 8) | `0.474 -> 0.204` (min `0.192`, **-56.96%**) |
| Training Throughput (Steady-State / Peak) | `349.2 tok/s` mean (iters 5–10) / `402.3 tok/s` peak |
| Peak Unified Memory | `23.311 GB` (`18.2%` of 128 GB M5 Max) |
| Wall Time (10 iters + 3 val evals) | `140 s` (zero OOM / zero errors) |
| Saved LoRA Adapter Size | `74 MB` (`adapters.safetensors`) |

### 2. End-to-End 60fps Silent Video Spotting (`spot.py`)

Live 6.0s 60fps silent launch-reel demo spotted against a 1,979-entry SFX taxonomy index:
- **Output:** `13` frame-exact cues across `5` negative audio lanes (`-1`, `-2`, `-4`, `-5`, `-6`) + `4` pre-hit silence pocket markers (`83–117 ms`).
- **Acoustic calibration:** `14.4 dB` target crest factor, `2.17 onsets/sec`, `0.46` negative-space ratio.
- **Validation:** `xmllint --noout timeline.fcpxml` **PASS** (`fcpxml version="1.10"`).

---

## Quickstart

```bash
# Spot any silent MP4 against a local folder of your licensed SFX stems:
python3 spot.py path/to/silent_launch_cut.mp4 \
  --sfx-dir path/to/my_licensed_sfx_library \
  --out-dir ./out

# Or spot against a pre-indexed SFX taxonomy JSON (e.g. sfx-taxonomy-1979.json):
python3 spot.py path/to/silent_launch_cut.mp4 \
  --library-index path/to/sfx-taxonomy-1979.json \
  --out-dir ./out
```

Outputs written to `./out/`:
- `spotting-edl.json` — Frame-exact multi-track JSON Spotting EDL + acoustic summary (`crest_factor_db`, `onset_density_per_sec`, `silence_pockets`) + matched library stems.
- `timeline.fcpxml` — Multi-lane FCPXML v1.10 ready to import into DaVinci Resolve / Final Cut Pro / Premiere Pro (`File -> Import -> Timeline`).

### FCPXML v1.10 Example Output

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat360p60" frameDuration="1/60s" width="640" height="360" />
    <asset id="r2" name="launchfoley_demo_60fps_silent" start="0s" duration="360/60s" hasVideo="1" format="r1" hasAudio="0">
      <media-rep kind="original-media" src="file:///path/to/launchfoley_demo_60fps_silent.mp4" />
    </asset>
    <asset id="r12" name="riser__swell.wav" start="0s" duration="108/60s" hasVideo="0" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file:///SFX_LIBRARY/riser__swell.wav" />
    </asset>
    <asset id="r14" name="sub-drop.wav" start="0s" duration="66/60s" hasVideo="0" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file:///SFX_LIBRARY/sub-drop.wav" />
    </asset>
  </resources>
  <library>
    <event name="LaunchFoley-Director">
      <project name="launchfoley_demo_60fps_silent_spotted">
        <sequence format="r1" duration="360/60s" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            <asset-clip ref="r2" offset="0s" name="launchfoley_demo_60fps_silent" start="0s" duration="360/60s" format="r1">
              <marker start="269/60s" duration="7/60s" value="SILENCE_POCKET (117ms): pre_hit_contrast_before_ev_11" />
              <asset-clip ref="r12" lane="-4" offset="161/60s" name="[riser] riser__swell.wav" start="0s" duration="108/60s" audioRole="effects.risers_tension">
                <adjust-volume amount="-8.5dB" />
              </asset-clip>
              <asset-clip ref="r14" lane="-1" offset="276/60s" name="[sub_hit] sub-drop.wav" start="0s" duration="66/60s" audioRole="effects.sub_bass">
                <adjust-volume amount="-1.5dB" />
              </asset-clip>
            </asset-clip>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
```

---

## Running Tests

```bash
pytest -v tests/test_spot.py
```

---

## License

Licensed under **MITNC-1.0** (`LicenseRef-MITNC-1.0`). See [LICENSE](./LICENSE) for full terms.
