"""run_smoke11_tokyo_neon_seam.py — Smoke 11.

Same scene + stickers + prompt as smoke 9, fired against the redeployed
StickerWorker that uses workflow_klein4b_seam_merge.json (adds a 2nd
KSampler pass at denoise=0.25 on a W/2-rolled equirect so the L/R seam
gets healed).
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import modal

from run_smoke9_tokyo_neon import EMPTY_STATE, PROMPT, STICKERS  # noqa: E402

RESULTS_PATH = Path("/tmp/pano_smoke11_results.json")


def fire(label: str, seed: int) -> dict:
    Worker = modal.Cls.from_name("studiotwin-panorama-stickers", "StickerWorker")
    worker = Worker()
    uuid = f"smoke11-{label}"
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
        print(f"   err: {r.get('error','')[:600]}")
    else:
        print(f"   url: {r.get('panorama_url','')[:140]}...")
        pcs = r.get("per_class_timings") or {}
        for cls, t in sorted(pcs.items(), key=lambda kv: kv[1], reverse=True)[:10]:
            print(f"      {cls:<28} {t:6.1f}s")
    return {"label": label, "wall_time_s": elapsed, "result": r}


def main() -> None:
    # Reuse seed 99002 (smoke 9 warm) so we can A/B compare against smoke 9
    # for "did the seam get fixed?" without confusing it with seed-variance.
    warm = fire("tokyo-neon-warm", seed=99002)
    RESULTS_PATH.write_text(json.dumps([warm], indent=2, default=str))
    print(f"==> wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
