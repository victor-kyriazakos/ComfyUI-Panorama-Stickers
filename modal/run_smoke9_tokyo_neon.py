"""run_smoke9_tokyo_neon.py — Smoke 9.

Denser env than smoke 7: 4 anchored real photo stickers + much heavier
prompt painted onto a Tokyo Shinjuku-style back-alley night.

Stickers (all from test_inputs_real, aspect 1.50):
  - tokyo_lantern_alley.jpg   front-centre — red paper lantern + alley
  - asakusa_shopfront.jpg     back-left    — traditional shopfront
  - kyoto_alley.jpg           right side   — narrow stone alley perspective
  - kyoto_pagoda_sunset.jpg   far overhead — distant city horizon silhouette

Run with: python modal/run_smoke9_tokyo_neon.py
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
    "equirectangular panorama (2:1). Cinematic Tokyo back-alley at neon hour, "
    "Shinjuku Golden Gai energy: a narrow asphalt lane glistening with recent "
    "rain reflecting magenta, cyan, and amber neon signage, dense walls of "
    "stacked Japanese kanji billboards in pink, electric blue, jade green, and "
    "tangerine, tangles of black overhead cables sagging between buildings, "
    "rows of red and white paper lanterns strung between weathered wooden "
    "facades, steam curling from a ramen counter doorway with backlit noren "
    "curtains, neon vending machines casting cold blue light onto stacked "
    "milk crates, a row of parked bicycles leaning beside a tiled wall, hand "
    "painted izakaya signage with chipped paint, faint silhouette of Tokyo "
    "Skytree against violet twilight haze in the deep background, drifting "
    "low fog at street level, puddles mirroring upside-down kanji, exhaust "
    "vents glowing warm orange, a tiny shrine tucked in a doorway with a "
    "single lit candle, distant taxi tail-lights smearing red along the wet "
    "road, faint cherry blossom petals carried on a cold breeze, gritty "
    "atmospheric depth, no people, hyperdetailed, photorealistic, cinematic "
    "neon-noir lighting, sharp focus, painterly atmosphere. Keep the horizon "
    "level. Match left and right edges."
)

STICKERS = [
    {
        # Tokyo lantern alley — front-centre defining feature, slightly below
        # horizon (alley pavement at viewer's feet level).
        "filename": "tokyo_lantern_alley.jpg",
        "pose": {"yaw_deg": 0.0, "pitch_deg": -2.0, "roll_deg": 0.0,
                 "hFOV_deg": 50.0, "source_aspect": 1.50},
    },
    {
        # Asakusa shopfront — back-left vista, traditional warm-lit storefront.
        "filename": "asakusa_shopfront.jpg",
        "pose": {"yaw_deg": -130.0, "pitch_deg": 0.0, "roll_deg": 0.0,
                 "hFOV_deg": 48.0, "source_aspect": 1.50},
    },
    {
        # Kyoto alley — right side mid-distance, deeper alley perspective.
        "filename": "kyoto_alley.jpg",
        "pose": {"yaw_deg": 70.0, "pitch_deg": -4.0, "roll_deg": 0.0,
                 "hFOV_deg": 45.0, "source_aspect": 1.50},
    },
    {
        # Kyoto pagoda sunset — far overhead, reframed as distant twilight
        # city silhouette behind the viewer.
        "filename": "kyoto_pagoda_sunset.jpg",
        "pose": {"yaw_deg": 160.0, "pitch_deg": 12.0, "roll_deg": 0.0,
                 "hFOV_deg": 55.0, "source_aspect": 1.50},
    },
]

RESULTS_PATH = Path("/tmp/pano_smoke9_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke9-{label}"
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
    cold = fire("tokyo-neon-cold", seed=99001)
    warm = fire("tokyo-neon-warm", seed=99002)
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
