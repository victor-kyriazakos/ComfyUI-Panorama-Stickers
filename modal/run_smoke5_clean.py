"""run_smoke5_clean.py — Smoke 5 (the team-shareable one).

Differences from prior smokes:
* Test stickers are real photographs from Unsplash (no overlay text,
  no saturated debug borders), so the LoRA isn't fighting the cartoon
  silhouettes on the warm path. Files in `test_inputs_real/`.
* Two stickers (not four) — kept clean and uncluttered.
* Prompt is elaborated — specific scene details (textures, props, light
  direction, weather) instead of just mood-preserving outpaint.

Scene chosen: cinematic industrial rooftop at twilight overlooking a
distant city skyline. Pairs cleanly with the two photo-style stickers
we have on hand (an orange electric motorcycle + the NYC skyline at
dusk).

    python modal/run_smoke5_clean.py

ETA ~3-4 min cold, $0.30 warm.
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
    "Fill the green spaces according to the image. Outpaint as a seamless 360 "
    "equirectangular panorama (2:1). Cinematic industrial rooftop terrace at "
    "twilight golden hour: weathered concrete pavers with rainwater puddles "
    "catching low orange sunlight, exposed steel railings along the parapet, "
    "rusted HVAC ducts and vent stacks, a few wooden crates stacked against a "
    "graffiti-tagged brick wall, scattered string lights swaying in a soft "
    "breeze, the distant city skyline glowing on the far horizon, dramatic "
    "violet and amber clouds stretched across the sky, faint atmospheric haze "
    "softening the deep distance, warm window-light glowing from adjacent "
    "rooftop access doorways. Hyperdetailed, photorealistic, cinematic "
    "lighting, sharp focus, no people. Keep the horizon level. Match left and "
    "right edges."
)

STICKERS = [
    {
        "filename": "motorcycle.jpg",
        # Left-front foreground subject. Image aspect = 640:427 → 1.50.
        "pose": {"yaw_deg": -30.0, "pitch_deg": -5.0, "roll_deg": 0.0,
                 "hFOV_deg": 38.0, "source_aspect": 1.50},
    },
    {
        "filename": "nyc_skyline.jpg",
        # Back-right distant horizon vista. Wide hFOV → wide angular footprint
        # matching how a real skyline reads from a rooftop. Pitch slightly
        # positive — sky takes more of the image than ground.
        "pose": {"yaw_deg": 110.0, "pitch_deg": 6.0, "roll_deg": 0.0,
                 "hFOV_deg": 55.0, "source_aspect": 1.50},
    },
]

RESULTS_PATH = Path("/tmp/pano_smoke5_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke5-{label}"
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
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    cold = fire("rooftop-cold", seed=55001)
    warm = fire("rooftop-warm", seed=55002)
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
