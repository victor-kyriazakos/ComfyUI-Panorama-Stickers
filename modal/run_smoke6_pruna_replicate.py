"""run_smoke6_pruna_replicate.py — Smoke 6.

End-to-end paid-API upscaler, locally orchestrated, no Modal:

    smoke3 warm panorama 2K (2048x1024)
            |
            v
    PiDEquirectToTangentViews (20 ico face centres, FOV=72°, view_size=1024)
    -- imported from the local comfyui-pid clone on the fix/ico-blend
    -- branch, runs CPU-fast on the laptop (pure projection math)
            |  20 tiles x 1024x1024
            v
    Async fan-out -> Replicate prunaai/p-image-upscale
                     model: 80dc6fb... (latest)
                     input: { image, upscale_mode=factor, factor=4,
                              enhance_realism=true, enhance_details=true,
                              output_format=png }
            |  20 tiles x 4096x4096 (16MP each)
            v
    PiDTangentViewsToEquirect (FIXED: softmin partition of unity,
    softness=14°, from fix/ico-blend-star-artefacts)
            |
            v
    16K equirect -> S3 upload + presigned URL

Cost: 20 tiles x $0.01 = $0.20 Replicate + S3 transfer pennies. No GPU.

Sanity baseline: compare visually against
    studiotwin-tools/pid-smoke/comfy-envmap-ultimate/smoke4-courtyard-pid-8k/output_8k.png
(self-hosted PiD on Modal H100, $0.50 cold).
"""
from __future__ import annotations
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Pull in the local comfyui-pid checkout — we're on
# fix/ico-blend-star-artefacts which has the new softmin partition of unity.
PID_REPO = "/workspace/.openclaw/workspace/projects/studiotwin-platform/tools/comfyui-pid"
sys.path.insert(0, PID_REPO)
import types
# pid_tangent_views imports websocket transitively via the comfyui-pid
# package __init__; stub it so the import succeeds for our pure-math use.
sys.modules.setdefault("websocket", types.ModuleType("websocket"))

import numpy as np
import torch
from PIL import Image

from nodes.pid_tangent_views import (PiDEquirectToTangentViews,
                                      PiDTangentViewsToEquirect)

# Bigger images — Pillow refuses to decode 16K PNGs by default.
Image.MAX_IMAGE_PIXELS = None

# ---- Config ----
SMOKE3_WARM_KEY = (
    "studiotwin-tools/panorama-stickers/exploration/"
    "smoke3-courtyard-warm-low-cfg/panorama.png"
)
N_VIEWS = 20
TILE_FOV_DEG = 72.0
VIEW_SIZE = 1024              # per-tile side -> 4096 after factor=4 upscale
UPSCALE_FACTOR = 4            # Pruna linear scale per side -> 16MP per tile
SOFTNESS_DEG = 14.0           # the new partition-of-unity knob
OUTPUT_H = 8192               # 16K equirect (8192 x 16384)

PRUNA_VERSION = "80dc6fbdb8433a6878adb3c0908290e88ad5943b3d729a9155cc8dbd143c1d5d"
REPLICATE_API = "https://api.replicate.com/v1"

LOCAL_ROOT = Path("/tmp/smoke6")
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
TILE_LO_DIR = LOCAL_ROOT / "tiles_lo"
TILE_HI_DIR = LOCAL_ROOT / "tiles_hi"
TILE_LO_DIR.mkdir(exist_ok=True)
TILE_HI_DIR.mkdir(exist_ok=True)
RESULTS_PATH = LOCAL_ROOT / "results.json"


# ---- Local pipeline ----

def _ensure_creds() -> dict:
    """Load .env and verify the keys we need are set."""
    env_file = Path("/workspace/.openclaw/.env")
    creds: dict = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            creds[k.strip()] = v.strip()
            os.environ.setdefault(k.strip(), v.strip())
    for required in ("REPLICATE_API_TOKEN", "VP_CLOUD_RUNNER_ACCESS_KEY",
                     "VP_CLOUD_RUNNER_SECRET"):
        if not os.environ.get(required):
            raise RuntimeError(f"{required} missing from env")
    return creds


def fetch_smoke3_panorama() -> Path:
    """Pull the smoke 3 warm panorama from S3 to local /tmp/."""
    import boto3
    from botocore.config import Config
    local = LOCAL_ROOT / "input_panorama.png"
    if local.exists():
        return local
    s3 = boto3.client(
        "s3", region_name="eu-west-1",
        aws_access_key_id=os.environ["VP_CLOUD_RUNNER_ACCESS_KEY"],
        aws_secret_access_key=os.environ["VP_CLOUD_RUNNER_SECRET"],
        config=Config(signature_version="s3v4"),
    )
    print(f"==> downloading s3://rt-vp-cloud/{SMOKE3_WARM_KEY}")
    s3.download_file("rt-vp-cloud", SMOKE3_WARM_KEY, str(local))
    return local


def extract_ico_tiles(panorama_path: Path) -> list[Path]:
    """Use the local PiDEquirectToTangentViews to extract 20 perspective tiles."""
    print(f"==> extracting {N_VIEWS} ico tiles "
          f"(FOV={TILE_FOV_DEG}°, view_size={VIEW_SIZE})")
    img = Image.open(panorama_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, 3)
    node = PiDEquirectToTangentViews()
    views, meta = node.to_views(t, str(N_VIEWS), VIEW_SIZE, float(TILE_FOV_DEG))
    # views: (N, F, F, 3) float in [0,1]
    paths: list[Path] = []
    for i in range(N_VIEWS):
        v = (views[i].clamp(0, 1).numpy() * 255).astype(np.uint8)
        p = TILE_LO_DIR / f"tile_{i:02d}.png"
        Image.fromarray(v).save(p)
        paths.append(p)
    # Persist metadata for the reblend step.
    (LOCAL_ROOT / "metadata.json").write_text(json.dumps(meta))
    print(f"   wrote {len(paths)} tiles to {TILE_LO_DIR}")
    return paths


# ---- Replicate fan-out ----

import urllib.request
import urllib.error


def _replicate_headers() -> dict:
    return {"Authorization": f"Token {os.environ['REPLICATE_API_TOKEN']}",
            "Content-Type": "application/json"}


def _replicate_post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers=_replicate_headers(), method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Replicate HTTP {e.code}: {body[:500]}") from e


def _replicate_get(url: str) -> dict:
    req = urllib.request.Request(url, headers=_replicate_headers())
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


async def upscale_one_tile(tile_idx: int, tile_path: Path) -> Path:
    out = TILE_HI_DIR / f"tile_{tile_idx:02d}_4x.png"
    if out.exists():
        return out

    loop = asyncio.get_event_loop()
    with open(tile_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    data_uri = f"data:image/png;base64,{b64}"

    body = {
        "version": PRUNA_VERSION,
        "input": {
            "image": data_uri,
            "upscale_mode": "factor",
            "factor": UPSCALE_FACTOR,
            "enhance_realism": True,
            "enhance_details": True,
            "output_format": "png",
            "output_quality": 100,
        },
    }
    submit = await loop.run_in_executor(
        None, lambda: _replicate_post(f"{REPLICATE_API}/predictions", body))
    poll_url = submit["urls"]["get"]
    t_submit = time.time()

    for _ in range(180):
        await asyncio.sleep(1.0)
        status = await loop.run_in_executor(None, lambda: _replicate_get(poll_url))
        if status["status"] == "succeeded":
            output = status["output"]
            if isinstance(output, list):
                output = output[0]
            # Download the upscaled PNG.
            await loop.run_in_executor(None,
                lambda: urllib.request.urlretrieve(output, out))
            elapsed = time.time() - t_submit
            print(f"   tile {tile_idx:02d}: ok ({elapsed:.1f}s) -> {out.name}")
            return out
        if status["status"] in ("failed", "canceled"):
            raise RuntimeError(
                f"tile {tile_idx} {status['status']}: {status.get('error')!s:.300}")
    raise TimeoutError(f"tile {tile_idx} timed out")


async def upscale_all(tile_paths: list[Path]) -> list[Path]:
    print(f"==> fanning out {len(tile_paths)} tiles to Replicate Pruna "
          f"(factor={UPSCALE_FACTOR})")
    t0 = time.time()
    sem = asyncio.Semaphore(10)  # gentle to the API + own rate limits

    async def with_limit(idx_path):
        async with sem:
            return await upscale_one_tile(*idx_path)
    out = await asyncio.gather(*(with_limit(p) for p in enumerate(tile_paths)))
    print(f"   fan-out done in {time.time()-t0:.1f}s "
          f"(~${len(out)*0.01:.2f} spent)")
    return list(out)


# ---- Reblend ----

def reblend_to_equirect(upscaled_tile_paths: list[Path]) -> Path:
    print(f"==> reblending {len(upscaled_tile_paths)} tiles -> "
          f"{2*OUTPUT_H}x{OUTPUT_H} equirect "
          f"(softness={SOFTNESS_DEG}°, fixed star-artefact blend)")
    meta = json.loads((LOCAL_ROOT / "metadata.json").read_text())
    # Sample shape so we can preallocate the stack.
    first = np.asarray(Image.open(upscaled_tile_paths[0]).convert("RGB"))
    F = first.shape[0]
    assert first.shape[1] == F, f"non-square tile: {first.shape}"
    stack = torch.empty(N_VIEWS, F, F, 3, dtype=torch.float32)
    for i, p in enumerate(upscaled_tile_paths):
        arr = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
        stack[i] = torch.from_numpy(arr)
    # Update view_size in meta because Pruna may have output a slightly
    # different square (e.g. ±1 px from the exact factor).
    meta["view_size"] = F
    node = PiDTangentViewsToEquirect()
    out_t = node.to_equirect(stack, meta, OUTPUT_H, SOFTNESS_DEG, True)[0]
    # out_t: (1, H, W, 3) float [0,1]
    out_arr = (out_t[0].numpy() * 255).astype(np.uint8)
    print(f"   reblend output shape = {out_arr.shape}")
    out_path = LOCAL_ROOT / "smoke6_pruna_16k.png"
    Image.fromarray(out_arr).save(out_path, "PNG", compress_level=3)
    print(f"   wrote {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    return out_path


# ---- Upload ----

def upload_to_s3(local: Path) -> str:
    import boto3
    from botocore.config import Config
    key = "studiotwin-tools/panorama-stickers/exploration/smoke6-pruna-16k/output_16k.png"
    s3 = boto3.client(
        "s3", region_name="eu-west-1",
        aws_access_key_id=os.environ["VP_CLOUD_RUNNER_ACCESS_KEY"],
        aws_secret_access_key=os.environ["VP_CLOUD_RUNNER_SECRET"],
        config=Config(signature_version="s3v4"),
    )
    print(f"==> uploading to s3://rt-vp-cloud/{key}")
    s3.upload_file(str(local), "rt-vp-cloud", key,
                   ExtraArgs={"ContentType": "image/png"})
    url = s3.generate_presigned_url(
        "get_object", Params={"Bucket": "rt-vp-cloud", "Key": key},
        ExpiresIn=7 * 86400,
    )
    return url


# ---- Entrypoint ----

async def main_async() -> None:
    _ensure_creds()
    panorama = fetch_smoke3_panorama()
    tiles_lo = extract_ico_tiles(panorama)
    tiles_hi = await upscale_all(tiles_lo)
    final = reblend_to_equirect(tiles_hi)
    presigned = upload_to_s3(final)
    RESULTS_PATH.write_text(json.dumps({
        "smoke3_input_key": SMOKE3_WARM_KEY,
        "n_views": N_VIEWS,
        "view_size_lo": VIEW_SIZE,
        "upscale_factor": UPSCALE_FACTOR,
        "softness_deg": SOFTNESS_DEG,
        "output_size_px": [2 * OUTPUT_H, OUTPUT_H],
        "presigned_url": presigned,
    }, indent=2))
    print(f"\n==> DONE\nURL: {presigned}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
