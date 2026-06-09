"""run_smoke4_pid_8k.py — Chain a PiD 4× upscale onto the smoke 3
courtyard panorama. Reuses the already-deployed
`studiotwin-envmap-baseline` Modal app (the EnvmapUltimateUpscaler worker)
+ the `pid-weights` Modal volume from prior text-to-env work.

Input: smoke3 warm panorama URL (2048×1024 ERP)
Target: 8192×4096 ERP via icosahedral perspective tiling + PiD
  (backbone=flux2, ckpt_type=2kto4k_2606, degrade_sigma=0.0 → faithful
  "clean LQ" calibration per the journal recommendation).

Expected cost ~$3 cold for the 8K pass on H100.

    python modal/run_smoke4_pid_8k.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import modal

# Smoke 3 warm panorama (the production-quality 4-sticker courtyard).
SMOKE3_WARM_URL = (
    "https://rt-vp-cloud.s3.amazonaws.com/studiotwin-tools/panorama-stickers/"
    "exploration/smoke3-courtyard-warm-low-cfg/panorama.png"
    "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIA3JU6ZLZYGYGJ7T6U%2F20260604%2Feu-west-1%2Fs3%2Faws4_request"
    "&X-Amz-Date=20260604T122301Z"
    "&X-Amz-Expires=604800"
    "&X-Amz-SignedHeaders=host"
    "&X-Amz-Signature=cd1cacad1df4b3f128d3652fa91fa05691b5e068e0e7610a28c4e7e97a9d4f2c"
)

PROMPT = (
    "A twilight outdoor courtyard with ancient stone ruins — a marble "
    "pillar, a weathered stone statue on a pedestal, an old oak tree, "
    "and a distant neon shop sign on a building wall. Soft golden-hour "
    "purple-pink sky, weathered cobblestone ground. "
    "Seamless 360 equirectangular panorama."
)

RESULTS_PATH = Path("/tmp/pano_smoke4_pid_8k_results.json")


def fire_pid_upscale() -> dict:
    Worker = modal.Cls.from_name(
        "studiotwin-envmap-baseline", "EnvmapUltimateUpscaler"
    )
    worker = Worker()
    uuid = "smoke4-courtyard-pid-8k"
    print(f"==> firing PiD 4× upscale uuid={uuid}")
    t0 = time.time()
    r = worker.run.remote(
        input_url=SMOKE3_WARM_URL,
        tiling="perspective",          # icosahedral tangent-view tiling
        target_res_w=8192,
        target_res_h=4096,
        pid_steps=6,
        degrade_sigma=0.0,             # clean LQ → faithful upscale
        backbone="flux2",
        ckpt_type="2kto4k_2606",       # color-drift-fixed variant
        debug=False,
        prompt=PROMPT,
        uuid=uuid,
        seed=0,
    )
    elapsed = time.time() - t0
    ok = isinstance(r, dict) and r.get("status") == "OK"
    print(f"==> PiD upscale: {'OK' if ok else 'ERROR'} ({elapsed:.1f}s)")
    if not ok:
        print(f"   err: {r.get('error','')[:600]}")
    else:
        print(f"   url: {(r.get('png_url') or r.get('hdr_url') or '')[:140]}...")
        pcs = r.get("per_class_timings") or {}
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": "pid-8k-cold", "wall_time_s": elapsed, "result": r}


def main() -> None:
    out = fire_pid_upscale()
    RESULTS_PATH.write_text(json.dumps([out], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
