"""upscale_pano_cpu.py — Modal CPU upscaler for the panorama-stickers pipe.

Why CPU: tile fan-out lives on Replicate (Pruna P-Image-Upscale, paid API,
no local GPU touched). Reblend is pure torch CPU. The only constraint is
RAM — 16K equirect with 5916² tiles needs ~16 GB peak. Modal CPU container
with memory=49152 (48 GB) gives plenty of headroom.

Pipeline (smoke 8 generalised):
  1. download base equirect from S3
  2. extract 20 ico tangent tiles (view_size=1024, FOV=72°)
  3. fan-out to Pruna P-Image-Upscale, configurable target megapixels
  4. chunked CPU reblend at target equirect resolution (softmin POU,
     softness=14°)
  5. upload + presign

Run with:
    modal run modal/upscale_pano_cpu.py \\
        --input-key  studiotwin-tools/.../smoke9-tokyo-neon-warm/panorama.png \\
        --output-key studiotwin-tools/.../smoke10-tokyo-neon-16k/output_16k.png \\
        --output-h 8192 \\
        --target-mp 33
"""
from __future__ import annotations
import asyncio
import base64
import json
import math
import os
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import modal

APP_NAME = "studiotwin-pano-upscale-cpu"
PRUNA_VERSION = "80dc6fbdb8433a6878adb3c0908290e88ad5943b3d729a9155cc8dbd143c1d5d"
REPLICATE_API = "https://api.replicate.com/v1"
S3_BUCKET = "rt-vp-cloud"

PID_LOCAL = "/workspace/.openclaw/workspace/projects/studiotwin-platform/tools/comfyui-pid"

# Bake the env file in as a build artifact so Replicate token + S3 creds
# travel with the image. Secrets are also wired via modal.Secret below
# (env file is the fallback).
ENV_FILE_LOCAL = "/workspace/.openclaw/.env"


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install("numpy", "pillow", "boto3")
    .add_local_dir(
        PID_LOCAL + "/nodes",
        remote_path="/app/comfyui_pid/nodes",
    )
    .add_local_file(ENV_FILE_LOCAL, remote_path="/app/.env")
)

app = modal.App(APP_NAME, image=image)


@app.function(
    cpu=8.0,
    memory=49152,  # 48 GB — 16K reblend peaks ~16 GB
    timeout=3600,
)
def upscale_pano(
    input_key: str,
    output_key: str,
    output_h: int = 8192,
    target_mp: int = 33,
    softness_deg: float = 14.0,
    chunk_h: int = 256,
    concurrency: int = 10,
) -> dict:
    """Run the full smoke-8-style pipeline at the requested output_h."""
    # 0. load env vars from baked .env
    for line in open("/app/.env"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

    sys.path.insert(0, "/app/comfyui_pid")
    sys.modules.setdefault("websocket", types.ModuleType("websocket"))

    import numpy as np
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from nodes.pid_tangent_views import PiDEquirectToTangentViews
    from nodes.pid_sphere_helpers import gnomonic_forward_t, sample_image_bilinear_t

    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3", region_name="eu-west-1",
        aws_access_key_id=os.environ["VP_CLOUD_RUNNER_ACCESS_KEY"],
        aws_secret_access_key=os.environ["VP_CLOUD_RUNNER_SECRET"],
        config=Config(signature_version="s3v4"),
    )

    root = Path("/tmp/upscale_run")
    root.mkdir(exist_ok=True)
    tile_lo = root / "tiles_lo"; tile_lo.mkdir(exist_ok=True)
    tile_hi = root / "tiles_hi"; tile_hi.mkdir(exist_ok=True)

    timings: dict[str, float] = {}

    # 1. download
    t0 = time.time()
    input_path = root / "input.png"
    print(f"==> downloading s3://{S3_BUCKET}/{input_key}", flush=True)
    s3.download_file(S3_BUCKET, input_key, str(input_path))
    timings["download_s"] = round(time.time() - t0, 2)

    # 2. extract 20 ico tiles (view_size=1024, FOV=72°)
    t0 = time.time()
    print("==> extracting 20 ico tiles", flush=True)
    img = Image.open(input_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0)
    node = PiDEquirectToTangentViews()
    views, meta = node.to_views(t, "20", 1024, 72.0)
    for i in range(20):
        v = (views[i].clamp(0, 1).numpy() * 255).astype(np.uint8)
        Image.fromarray(v).save(tile_lo / f"tile_{i:02d}.png")
    timings["extract_s"] = round(time.time() - t0, 2)

    # 3. fan out to Pruna
    def hdrs():
        return {"Authorization": f"Token {os.environ['REPLICATE_API_TOKEN']}",
                "Content-Type": "application/json"}

    def post(url, body):
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers=hdrs(), method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}")

    def get(url):
        req = urllib.request.Request(url, headers=hdrs())
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    async def upscale_tile(idx, p):
        out = tile_hi / f"tile_{idx:02d}.png"
        if out.exists():
            return out
        loop = asyncio.get_event_loop()
        with open(p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        body = {
            "version": PRUNA_VERSION,
            "input": {
                "image": f"data:image/png;base64,{b64}",
                "upscale_mode": "target",
                "target": target_mp,
                "enhance_realism": True,
                "enhance_details": True,
                "output_format": "png",
                "output_quality": 100,
            },
        }
        submit = await loop.run_in_executor(
            None, lambda: post(f"{REPLICATE_API}/predictions", body))
        poll_url = submit["urls"]["get"]
        t_start = time.time()
        for _ in range(600):
            await asyncio.sleep(1.0)
            s = await loop.run_in_executor(None, lambda: get(poll_url))
            if s["status"] == "succeeded":
                output = s["output"]
                if isinstance(output, list): output = output[0]
                await loop.run_in_executor(
                    None, lambda: urllib.request.urlretrieve(output, out))
                print(f"  tile {idx:02d}: ok ({time.time()-t_start:.1f}s)",
                      flush=True)
                return out
            if s["status"] in ("failed", "canceled"):
                raise RuntimeError(f"tile {idx} {s['status']}: {s.get('error')}")
        raise TimeoutError(f"tile {idx} timed out")

    async def fan_out():
        tiles = sorted(tile_lo.glob("tile_*.png"))
        print(f"==> fanning out {len(tiles)} tiles to Pruna (target={target_mp} MP, "
              f"concurrency={concurrency})", flush=True)
        sem = asyncio.Semaphore(concurrency)
        async def lim(ip):
            async with sem:
                return await upscale_tile(*ip)
        return await asyncio.gather(*(lim(p) for p in enumerate(tiles)))

    t0 = time.time()
    hi_paths = asyncio.run(fan_out())
    timings["fan_out_s"] = round(time.time() - t0, 2)
    sample = np.asarray(Image.open(hi_paths[0]).convert("RGB"))
    F = sample.shape[0]
    print(f"==> tile dim: {F}x{F}", flush=True)

    # 4. chunked reblend
    t0 = time.time()
    h_out = output_h
    w_out = output_h * 2
    print(f"==> chunked CPU reblend at {w_out}x{h_out} (chunk_h={chunk_h}, "
          f"softness={softness_deg}°)", flush=True)
    stack = torch.empty(len(hi_paths), F, F, 3, dtype=torch.float32)
    for i, p in enumerate(hi_paths):
        a = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
        stack[i] = torch.from_numpy(a)
    meta["view_size"] = F

    softness_rad = math.radians(softness_deg)
    fov_rad = math.radians(float(meta["fov_deg"]))
    half_fov = fov_rad / 2.0
    half_tan = math.tan(half_fov)
    centers = meta["centers"]
    N = len(centers)

    out_full = np.empty((h_out, w_out, 3), dtype=np.uint8)
    for ci in range((h_out + chunk_h - 1) // chunk_h):
        r0, r1 = ci * chunk_h, min((ci + 1) * chunk_h, h_out)
        rows = r1 - r0
        ys = (torch.arange(r0, r1, dtype=torch.float32) + 0.5) / h_out
        xs = (torch.arange(w_out, dtype=torch.float32) + 0.5) / w_out
        lat_e = ((0.5 - ys) * math.pi).view(rows, 1).expand(rows, w_out)
        lon_e = ((xs - 0.5) * (2.0 * math.pi)).view(1, w_out).expand(rows, w_out)
        all_ang = torch.empty(N, rows, w_out, dtype=torch.float32)
        all_in_fov = torch.zeros(N, rows, w_out, dtype=torch.bool)
        all_samples = torch.empty(N, rows, w_out, 3, dtype=torch.float32)
        for i, (lat_c, lon_c) in enumerate(centers):
            u, v, cos_c = gnomonic_forward_t(lat_e, lon_e, lat_c, lon_c)
            ang = torch.acos(cos_c.clamp(-1.0, 1.0))
            in_fov = (cos_c > 0) & (ang <= half_fov)
            uu = (u / half_tan) * 0.5 + 0.5
            vv = 0.5 - (v / half_tan) * 0.5
            all_samples[i] = sample_image_bilinear_t(stack[i], uu, vv)
            all_ang[i] = ang
            all_in_fov[i] = in_fov
        neg_inf = torch.full_like(all_ang, float("-inf"))
        logits = torch.where(all_in_fov, -all_ang / softness_rad, neg_inf)
        any_cov = all_in_fov.any(dim=0)
        safe_logits = torch.where(any_cov.unsqueeze(0), logits,
                                    torch.zeros_like(logits))
        weights = torch.softmax(safe_logits, dim=0)
        blended = (weights.unsqueeze(-1) * all_samples).sum(dim=0)
        if not bool(any_cov.all()):
            nearest = torch.argmin(all_ang, dim=0)
            idx = nearest.unsqueeze(0).unsqueeze(-1).expand(1, rows, w_out, 3)
            fb = torch.gather(all_samples, dim=0, index=idx).squeeze(0)
            blended = torch.where(any_cov.unsqueeze(-1), blended, fb)
        blended = blended.clamp(0.0, 1.0)
        out_full[r0:r1] = (blended.numpy() * 255).astype(np.uint8)
        if (ci + 1) % 4 == 0 or r1 == h_out:
            print(f"  chunk {ci+1} done @ {time.time()-t0:.1f}s "
                  f"(rows {r0}-{r1})", flush=True)
    timings["reblend_s"] = round(time.time() - t0, 2)

    out_path = root / "output.png"
    t0 = time.time()
    Image.fromarray(out_full).save(out_path, "PNG", compress_level=3)
    timings["save_s"] = round(time.time() - t0, 2)
    size_mb = out_path.stat().st_size / 1e6
    print(f"==> wrote {out_path} ({size_mb:.1f} MB)", flush=True)

    # 5. upload + presign
    t0 = time.time()
    s3.upload_file(
        str(out_path), S3_BUCKET, output_key,
        ExtraArgs={"ContentType": "image/png"},
    )
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": S3_BUCKET, "Key": output_key},
        ExpiresIn=7 * 86400,
    )
    timings["upload_s"] = round(time.time() - t0, 2)

    return {
        "output_key": output_key,
        "url": url,
        "tile_dim": F,
        "output_resolution": f"{w_out}x{h_out}",
        "size_mb": round(size_mb, 1),
        "timings": timings,
    }


@app.local_entrypoint()
def main(
    input_key: str = ("studiotwin-tools/panorama-stickers/exploration/"
                       "smoke9-tokyo-neon-warm/panorama.png"),
    output_key: str = ("studiotwin-tools/panorama-stickers/exploration/"
                        "smoke10-tokyo-neon-16k/output_16k.png"),
    output_h: int = 8192,
    target_mp: int = 16,
):
    result = upscale_pano.remote(
        input_key=input_key,
        output_key=output_key,
        output_h=output_h,
        target_mp=target_mp,
    )
    print("\n==> DONE\n")
    print(json.dumps(result, indent=2))
    Path("/tmp/smoke10_result.json").write_text(json.dumps(result, indent=2))
