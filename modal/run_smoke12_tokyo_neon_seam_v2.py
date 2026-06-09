"""run_smoke12_tokyo_neon_seam_v2.py — Smoke 12.

Same scene/prompt/seed as smoke 11, against the v2 seam-merge workflow:
  - PanoramaSeamPrep seam_width_px=256, blur=32
  - SetLatentNoiseMask wired between VAEEnc2 and KSampler2
  - 2nd KSampler denoise=0.65 (masked, so only the seam band gets regen)
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import modal

from run_smoke9_tokyo_neon import EMPTY_STATE, PROMPT, STICKERS


def main() -> None:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = "smoke12-tokyo-neon-warm"
    print(f"==> firing {uuid}")
    t0 = time.time()
    r = worker.run.remote(
        state_json=json.dumps(EMPTY_STATE, separators=(",", ":")),
        prompt=PROMPT, seed=99002, uuid=uuid, stickers=STICKERS,
    )
    elapsed = time.time() - t0
    ok = isinstance(r, dict) and r.get("status") == "OK"
    print(f"==> {'OK' if ok else 'ERROR'} ({elapsed:.1f}s)")
    if not ok:
        print(f"   err: {r.get('error','')[:600]}")
    else:
        print(f"   url: {r.get('panorama_url','')[:140]}...")
        pcs = r.get("per_class_timings") or {}
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:10]:
            print(f"      {cls:<28} {t:6.1f}s")
    Path("/tmp/pano_smoke12_results.json").write_text(
        json.dumps({"label": uuid, "wall_time_s": elapsed, "result": r}, indent=2,
                    default=str))


if __name__ == "__main__":
    main()
