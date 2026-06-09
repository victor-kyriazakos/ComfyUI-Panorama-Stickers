"""run_smoke.py — fire one StickerWorker.run inference with the
state_json baked into the upstream example workflow. Use this as the
first cold + warm smoke against the deployed app.

    modal deploy modal/modal_app.py
    python modal/run_smoke.py

Estimated cost: ~$2.50 cold / ~$0.40 warm on H100. Run cost reflects
sage CUDA kernel compile on cold #1 + Klein 4B model load (~7 GB UNET).

Output: presigned S3 URL of the 2048×1024 ERP. Eyeball it with the
html-360-viewer demo
(https://progamergov.github.io/html-360-viewer/).
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import modal

# Empty-state placeholder. To exercise actual sticker placement, replace
# with the state_json from a real Vue editor session or hand-roll one
# per STICKER_SCHEMA.md. The fields below match the
# `Default state` constant in
# panorama-stickers/comfyui_pano_suite/core/state.py.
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
        "version": 1,
        "groups": [],
        "active_group_id": None,
        "active_layer_id": None,
    },
    "painting_layer": None,
    "cutout_render_layer": None,
    "active": {
        "selected_sticker_id": None,
        "selected_shot_id": None,
    },
}

PROMPT = (
    "Fill the green spaces according to the image. "
    "Outpaint as a seamless 360 equirectangular panorama (2:1). "
    "Keep the horizon level. Match left and right edges."
)
SEED = 12345
RESULTS_PATH = Path("/tmp/pano_stickers_smoke_results.json")


def fire(label: str, state: dict) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke-{label}"
    print(f"==> firing {label} uuid={uuid}")
    t0 = time.time()
    r = worker.run.remote(
        state_json=json.dumps(state, separators=(",", ":")),
        prompt=PROMPT,
        seed=SEED,
        uuid=uuid,
    )
    elapsed = time.time() - t0
    ok = isinstance(r, dict) and r.get("status") == "OK"
    print(f"==> {label}: {'OK' if ok else 'ERROR'} ({elapsed:.1f}s)")
    if not ok:
        print(f"   err: {r.get('error','')[:400]}")
    else:
        print(f"   url: {r.get('panorama_url','')[:120]}...")
        pcs = r.get("per_class_timings") or {}
        print(f"   top per-class:")
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    cold = fire("klein4b-empty-cold", EMPTY_STATE)
    warm = fire("klein4b-empty-warm", EMPTY_STATE)
    RESULTS_PATH.write_text(json.dumps([cold, warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
