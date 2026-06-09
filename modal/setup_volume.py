"""setup_volume.py — one-shot job that populates the
studiotwin-panorama-stickers-models Modal volume with the four model
files the FLUX.2 Klein 4B + LoRA workflow needs.

Run once before the first `modal deploy`:

    modal run modal/setup_volume.py

Estimated cost: ~$0.30 (hf-transfer pulls ~13 GB on a CPU container).

Layout written:
    /models/diffusion_models/flux-2-klein-base-4b.safetensors        # ~7 GB
    /models/text_encoders/qwen_3_4b.safetensors                      # ~4.5 GB
    /models/vae/flux2-vae.safetensors                                # ~330 MB
    /models/loras/flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors  # ~250 MB
    /models/.cache/{torch_inductor,triton,huggingface,sage}/         # empty dirs

Repo IDs are best-guess based on the workflow filenames; if any download
404s, edit the CANDIDATES list and re-run. The script is idempotent —
already-present files are skipped.

NOTE 2026-06-04: the Qwen 3 4B text encoder repo path is unconfirmed.
The workflow names the file `qwen_3_4b.safetensors` with CLIPLoader
type=`flux2`, which strongly implies a Comfy-Org or kijai-curated
variant. Until I find the official mirror, the first candidate below
is a placeholder — verify before running.
"""
from __future__ import annotations
from pathlib import Path
import modal

APP_NAME = "studiotwin-panorama-stickers-setup"
MODELS_VOLUME_NAME = "studiotwin-panorama-stickers-models"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .pip_install("huggingface_hub[hf_transfer]==0.27.1")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# (subdir, target filename, [(repo_id, src_filename), ...candidates])
# Sources confirmed 2026-06-04 via comfy.org/tutorials/flux/flux-2-klein +
# Comfy-Org HF repos. Using the FP8 variant of the base model to keep cold
# UNETLoader time down (same trade-off that worked on the text-to-env worker).
DOWNLOADS = [
    (
        "diffusion_models",
        "flux-2-klein-base-4b-fp8.safetensors",
        [
            ("black-forest-labs/FLUX.2-klein-base-4b-fp8",
             "flux-2-klein-base-4b-fp8.safetensors"),
            ("Comfy-Org/flux2-dev",
             "split_files/diffusion_models/flux-2-klein-base-4b-fp8.safetensors"),
        ],
    ),
    (
        "text_encoders",
        "qwen_3_4b.safetensors",
        [
            ("Comfy-Org/vae-text-encorder-for-flux-klein-4b",
             "split_files/text_encoders/qwen_3_4b.safetensors"),
            ("Comfy-Org/z_image_turbo",
             "split_files/text_encoders/qwen_3_4b.safetensors"),
        ],
    ),
    (
        "vae",
        "flux2-vae.safetensors",
        [
            ("Comfy-Org/vae-text-encorder-for-flux-klein-4b",
             "split_files/vae/flux2-vae.safetensors"),
            ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"),
        ],
    ),
    (
        "loras",
        "flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors",
        [
            ("nomadoor/flux-2-klein-4B-360-erp-outpaint-lora",
             "flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors"),
        ],
    ),
]


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=3600,
    cpu=2,
    memory=4096,
)
def populate() -> str:
    from huggingface_hub import hf_hub_download
    import shutil

    root = Path("/models")

    for subdir, dest_name, candidates in DOWNLOADS:
        target_dir = root / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / dest_name
        if target.exists():
            sz = target.stat().st_size / 1e9
            print(f"OK already present: {target} ({sz:.2f} GB)")
            continue

        last_err: Exception | None = None
        for repo_id, src_filename in candidates:
            try:
                print(f"==> trying {repo_id} :: {src_filename}")
                local_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=src_filename,
                    local_dir=str(target_dir / ".cache"),
                )
                shutil.move(local_path, str(target))
                sz = target.stat().st_size / 1e9
                print(f"==> downloaded {sz:.2f} GB to {target}")
                break
            except Exception as e:
                print(f"==> {repo_id}/{src_filename} failed: {e}")
                last_err = e
        else:
            raise RuntimeError(
                f"all repo candidates failed for {dest_name}; "
                f"last err: {last_err}"
            )

    # Pre-create the persistent JIT cache dirs the runtime worker uses.
    cache_root = root / ".cache"
    for sub in ("torch_inductor", "triton", "huggingface", "sage"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    print(f"==> pre-created cache dirs under {cache_root}")

    volume.commit()
    return "OK"


@app.local_entrypoint()
def main() -> None:
    print(populate.remote())
