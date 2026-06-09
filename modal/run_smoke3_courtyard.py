"""run_smoke3_courtyard.py — Run 3: place 4 stickers (OAK, PILLAR, STONE,
KAFE) at the poses from EXPLORATION-JOURNAL.md §7 and watch the LoRA
outpaint the full courtyard scene around all of them.

    python modal/run_smoke3_courtyard.py

Each PanoramaStickers compose ran in ~0.4s on smoke 2; expect +1.2s
extra wall vs the single-sticker case = ~71s cold / ~19s warm. Cost
~$1.50 cold + ~$0.30 warm.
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
    "painting": {
        "version": 1, "groups": [], "paint": {"strokes": []},
        "mask": {"strokes": []}, "raster_objects": [],
    },
    "painting_layer": None,
    "active": {"selected_sticker_id": None, "selected_shot_id": None},
}

PROMPT = (
    "Fill the green spaces according to the image. "
    "Outpaint as a seamless 360 equirectangular panorama (2:1). "
    "A twilight outdoor courtyard with ancient stone ruins — a marble "
    "pillar, a weathered stone statue on a pedestal, an old oak tree, "
    "and a distant neon shop sign on a building wall. Soft golden-hour "
    "purple-pink sky, weathered cobblestone ground. "
    "Keep the horizon level. Match left and right edges."
)

# Poses from EXPLORATION-JOURNAL.md §7 — composed by eyeballing what each
# sticker depicts and where it should sit on a sphere around the camera.
STICKERS = [
    {
        "filename": "sticker_a_tree.png",
        "pose": {"yaw_deg": -45.0, "pitch_deg": 0.0,  "roll_deg": 0.0,
                 "hFOV_deg": 40.0, "source_aspect": 1.0},
    },
    {
        "filename": "sticker_b_pillar.png",
        "pose": {"yaw_deg": -135.0, "pitch_deg": 0.0, "roll_deg": 0.0,
                 "hFOV_deg": 35.0, "source_aspect": 1.0},
    },
    {
        "filename": "sticker_d_statue.png",
        "pose": {"yaw_deg": 30.0,  "pitch_deg": -5.0, "roll_deg": 0.0,
                 "hFOV_deg": 25.0, "source_aspect": 1.0},
    },
    {
        "filename": "sticker_c_neon.png",
        "pose": {"yaw_deg": 120.0, "pitch_deg": 15.0, "roll_deg": 0.0,
                 "hFOV_deg": 30.0, "source_aspect": 1.0},
    },
]

RESULTS_PATH = Path("/tmp/pano_smoke3_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke3-{label}"
    print(f"==> firing {label} uuid={uuid}")
    t0 = time.time()
    r = worker.run.remote(
        state_json=json.dumps(EMPTY_STATE, separators=(",", ":")),
        prompt=PROMPT,
        seed=seed,
        uuid=uuid,
        stickers=STICKERS,
    )
    elapsed = time.time() - t0
    ok = isinstance(r, dict) and r.get("status") == "OK"
    print(f"==> {label}: {'OK' if ok else 'ERROR'} ({elapsed:.1f}s)")
    if not ok:
        print(f"   err: {r.get('error','')[:600]}")
    else:
        print(f"   url: {r.get('panorama_url','')[:140]}...")
        pcs = r.get("per_class_timings") or {}
        print(f"   top per-class:")
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:10]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    cold = fire("courtyard-cold", seed=33001)
    warm = fire("courtyard-warm-low-cfg", seed=33002)
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
