"""run_smoke7_rich_japan.py — Smoke 7.

Fresh rich-scene panorama generation, no cartoon stickers.

Three photo-real Unsplash images anchored at narrative positions on the
sphere, with an elaborate prompt that paints in specific environmental
detail (cobblestone paths, paper lanterns, drifting cherry petals, moss
on stone walls, golden-hour cloud structure, etc.) rather than just
"mood-preserve outpaint":

Stickers:
  - hakone_torii_lake.jpg  (red torii standing in misty lake)
  - kyoto_pagoda_sunset.jpg (Yasaka-style pagoda + Kyoto cityscape at sunset)
  - sakura_branch.jpg      (cherry blossom branch close-up)

Run with: python modal/run_smoke7_rich_japan.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import modal

EMPTY_STATE = {
    "version": 1,
    "projection_model": "pinhole_rectilinear",
    "alpha_mode": "straight",
    "coverage": 360,
    "bg_color": "#00ff00",
    "output_preset": 2048,
    "assets": {},
    "stickers": [],
    "shots": [],
    "painting": {"version": 1, "groups": [], "paint": {"strokes": []},
                  "mask": {"strokes": []}, "raster_objects": []},
    "painting_layer": None,
    "active": {"selected_sticker_id": None, "selected_shot_id": None},
}

PROMPT = (
    "Fill the green spaces according to the image. Outpaint as a seamless 360 "
    "equirectangular panorama (2:1). Cinematic Kyoto temple courtyard at "
    "golden hour: an ancient wooden temple complex with curved tiled rooftops "
    "and red lacquered timber framing, weathered grey cobblestone paths lined "
    "with stone toro lanterns glowing soft amber, moss-covered stone walls "
    "with delicate carvings, a tranquil koi pond reflecting violet and rose "
    "twilight clouds, drifting pink cherry blossom petals carried on a gentle "
    "spring breeze, paper lanterns strung between cedar pillars casting warm "
    "pools of light, a far horizon of forested mountains in soft atmospheric "
    "haze, golden sunset light streaming through the branches casting long "
    "shadows across the courtyard, distant mist rising over a misty lake "
    "with a vermillion red torii gate, faint sound of a temple bell, "
    "raked white gravel patterns in a zen rock garden, bamboo whistle in the "
    "breeze. Hyperdetailed, photorealistic, cinematic golden-hour lighting, "
    "sharp focus, no people, painterly atmosphere. Keep the horizon level. "
    "Match left and right edges."
)

STICKERS = [
    {
        # Red torii in the misty lake — back-left of camera, slightly below
        # horizon (rooted in water).
        "filename": "hakone_torii_lake.jpg",
        "pose": {"yaw_deg": -110.0, "pitch_deg": -3.0, "roll_deg": 0.0,
                 "hFOV_deg": 45.0, "source_aspect": 1.30},
    },
    {
        # Yasaka pagoda + Kyoto sunset cityscape — front-right horizon vista.
        "filename": "kyoto_pagoda_sunset.jpg",
        "pose": {"yaw_deg": 40.0, "pitch_deg": 4.0, "roll_deg": 0.0,
                 "hFOV_deg": 52.0, "source_aspect": 1.50},
    },
    {
        # Cherry blossom branch — front-centre close-up, slightly overhead.
        "filename": "sakura_branch.jpg",
        "pose": {"yaw_deg": 0.0, "pitch_deg": 22.0, "roll_deg": 0.0,
                 "hFOV_deg": 38.0, "source_aspect": 1.50},
    },
]

RESULTS_PATH = Path("/tmp/pano_smoke7_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke7-{label}"
    print(f"==> firing {label} uuid={uuid}")
    t0 = time.time()
    r = worker.run.remote(
        state_json=json.dumps(EMPTY_STATE, separators=(",", ":")),
        prompt=PROMPT, seed=seed, uuid=uuid, stickers=STICKERS,
    )
    elapsed = time.time() - t0
    ok = isinstance(r, dict) and r.get("status") == "OK"
    print(f"==> {label}: {'OK' if ok else 'ERROR'} ({elapsed:.1f}s)")
    if not ok:
        print(f"   err: {r.get('error','')[:400]}")
    else:
        print(f"   url: {r.get('panorama_url','')[:140]}...")
        pcs = r.get("per_class_timings") or {}
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    # Two seeds for variety + to dodge ComfyUI's prompt cache.
    cold = fire("kyoto-temple-cold", seed=77001)
    warm = fire("kyoto-temple-warm", seed=77002)
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
