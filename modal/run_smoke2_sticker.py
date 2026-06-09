"""run_smoke2_sticker.py — Run 2: place ONE sticker (the oak tree) on
the panorama at a known pose, see the LoRA outpaint the rest of the
scene around it. Uses the §3.1 sticker_state envelope from
STICKER_SCHEMA.md. The sticker file is baked into the image at
/app/ComfyUI/input/sticker_a_tree.png via add_local_dir in modal_app.py.

    modal deploy modal/modal_app.py     # bake test_inputs/ into image
    python modal/run_smoke2_sticker.py

Expected cost: ~$1.50 cold, ~$0.30 warm.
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
    "An outdoor twilight courtyard with a tall ancient oak tree, "
    "weathered stone path, soft golden-hour sky. "
    "Keep the horizon level. Match left and right edges."
)

# Pose for the oak — see EXPLORATION-JOURNAL.md §7.
OAK_POSE = {
    "yaw_deg": -45.0,    # left-front of camera
    "pitch_deg": 0.0,    # center at horizon (trunk down, foliage up)
    "roll_deg": 0.0,
    "hFOV_deg": 40.0,    # close-medium, foreground subject
    # Sticker image is 768x768 → square → source_aspect = 1.0
    "source_aspect": 1.0,
}

RESULTS_PATH = Path("/tmp/pano_smoke2_sticker_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke2-{label}"
    print(f"==> firing {label} uuid={uuid}")
    t0 = time.time()
    r = worker.run.remote(
        state_json=json.dumps(EMPTY_STATE, separators=(",", ":")),
        prompt=PROMPT,
        seed=seed,
        uuid=uuid,
        sticker_filename="sticker_a_tree.png",
        sticker_pose=OAK_POSE,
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
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    cold = fire("oak-cold", seed=22001)
    warm = fire("oak-warm", seed=22002)  # vary seed to bypass ComfyUI prompt cache
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
