"""modal_app.py — exploration scaffold for the FLUX.2 Klein 4B sticker-
outpaint pipeline on Modal. Mirrors the studiotwin-envmap-baseline
`EnvmapWorker` pattern from comfyui-pid (H100, sage + highvram + triton
+ fast launch flags, persistent JIT caches on the volume, per-class
timing via the ComfyUI WebSocket "executing" events), but pared down
to a single worker class against one workflow JSON.

Not yet deployed — see EXPLORATION-JOURNAL.md §4 + §7. Run order:

  modal run    modal/setup_volume.py     # download models, ~$0.30
  modal deploy modal/modal_app.py        # standup, free
  modal run    modal/run_smoke.py        # smoke test, ~$2.50 cold

Workflow file is the upstream
example_workflows/flux-2-klein-4B-360-erp-outpaint.json baked into
/app/workflow/api.json via add_local_file. The state_json widget is
patched per-call so the runner controls sticker placement.
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
import time
import uuid as _uuid
from pathlib import Path
from urllib.error import URLError

import modal

APP_NAME = "studiotwin-panorama-stickers"
MODELS_VOLUME_NAME = "studiotwin-panorama-stickers-models"
S3_BUCKET = "rt-vp-cloud"
S3_PREFIX = "studiotwin-tools/panorama-stickers/exploration"

# Workflow node IDs from example_workflows/flux-2-klein-4B-360-erp-outpaint.json
# — patched per-call so a runner can swap state_json without rebuilding.
STATE_JSON_NODE_ID = "70"        # PanoramaStickers — state_json widget index 3
KSAMPLER_NODE_ID = "31"          # KSampler — seed widget index 0
POSITIVE_PROMPT_NODE_ID = "6"    # CLIPTextEncode (Positive)
SAVE_IMAGE_NODE_ID = "66"        # SaveImage

# Pinned ComfyUI master SHA — bump in sync with the comfyui-pid stack
# (see comfyui-pid/modal/envmap_runner/modal_app.py for the canonical
# pin). FLUX.2 Klein support landed in Comfy-Org/ComfyUI master after
# 2026-05-27, so we just track master here until something breaks.
COMFY_SHA = "dc10c0133ebd"

# Local clone of the upstream custom node we're vendoring into the image.
PANO_NODE_LOCAL = (
    "/workspace/.openclaw/workspace/studiotwin-tools/panorama-stickers"
)


# ---------------------------------------------------------------------------
# Image — cu13.0 base so sageattention's CUDA kernels actually load
# ---------------------------------------------------------------------------

comfy_image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime",
        add_python="3.12",
    )
    .apt_install("git", "libgl1", "libglx-mesa0", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "websocket-client==1.9.0",
        "boto3",
        "huggingface_hub[hf_transfer]==0.27.1",
        "pillow",
        "numpy",
        "opencv-python-headless",
        "av",  # PyAV — Panorama Preview node uses it for video encoding
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_commands(
        f"git clone https://github.com/Comfy-Org/ComfyUI.git /app/ComfyUI",
        f"cd /app/ComfyUI && git checkout {COMFY_SHA}",
        "pip install -r /app/ComfyUI/requirements.txt",
        "pip install sageattention",  # cu130 wheel — kernels load on first use
        "mkdir -p /app/output",
    )
    .add_local_file(
        # workflow_klein4b_seam_merge.json (v6) — adds a SeamPrep→VAEEnc→
        # KSampler(text-only, denoise=0.85)→LatentCompositeMasked→VAEDec→
        # SeamPrep tail. The 2nd pass denoises the rolled latent at high
        # strength but the LatentCompositeMasked splice preserves the
        # original outside-mask latent byte-perfect; only the masked seam
        # band gets repainted, naturally bridging into untouched surroundings.
        "/workspace/.openclaw/workspace/studiotwin-tools/panorama-stickers/"
        "modal/workflow_klein4b_seam_merge.json",
        remote_path="/app/workflow/api.json",
    )
    .add_local_dir(
        PANO_NODE_LOCAL,
        remote_path="/app/ComfyUI/custom_nodes/comfyui-panorama-stickers",
        ignore=["modal", "modal/**", "**/__pycache__", "**/__pycache__/**",
                ".git", ".git/**", "node_modules", "node_modules/**",
                "test_inputs", "test_inputs/**",
                "test_inputs_real", "test_inputs_real/**"],
    )
    .add_local_dir(
        # Smoke 5 onward uses photo-realistic Unsplash test images (instead of
        # the cartoon silhouettes in test_inputs/), so the LoRA outpaint isn't
        # cluttered by overlay text + saturated borders on the warm path.
        "/workspace/.openclaw/workspace/studiotwin-tools/panorama-stickers/test_inputs_real",
        remote_path="/app/ComfyUI/input",
    )
)


# ---------------------------------------------------------------------------
# App + volume + secret
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME)

models_volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=True)
aws_secret = modal.Secret.from_name("studiotwin-aws")


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _editor_to_api(editor: dict, object_info: dict) -> dict:
    """Convert a ComfyUI editor-format workflow JSON (`{nodes: [...], links: [...]}`)
    into the API-format dict (`{<node_id_str>: {class_type, inputs: {...}}}`) that
    the /prompt endpoint accepts. Requires the live server's /object_info dump
    so we know each node class's input-name ordering and which widgets have a
    `control_after_generate` secondary widget."""
    link_map: dict[int, tuple[int, int]] = {}
    for link in editor.get("links", []):
        # link = [link_id, from_node, from_slot, to_node, to_slot, type]
        if not isinstance(link, list) or len(link) < 3:
            continue
        link_map[link[0]] = (link[1], link[2])

    api: dict[str, dict] = {}
    skipped: list[str] = []
    for node in editor.get("nodes", []):
        node_id = str(node["id"])
        cls = node["type"]
        # Skip nodes ComfyUI doesn't know about (e.g. MarkdownNote ships in
        # ComfyUI-Custom-Scripts, which we don't install — these are UI-only
        # documentation nodes that block the /prompt validator if left in).
        # Also skip bypassed (mode=4) and muted (mode=2) nodes per editor convention.
        if cls not in object_info:
            skipped.append(f"{node_id}={cls}")
            continue
        if node.get("mode") in (2, 4):
            skipped.append(f"{node_id}={cls}(mode={node.get('mode')})")
            continue
        info = object_info.get(cls, {}).get("input", {}) or {}
        required = info.get("required", {}) or {}
        optional = info.get("optional", {}) or {}
        ordered_names = list(required.keys()) + list(optional.keys())

        inputs_out: dict[str, object] = {}
        connected_names: set[str] = set()
        for inp in node.get("inputs", []) or []:
            link_id = inp.get("link")
            if link_id is None:
                continue
            wired = link_map.get(link_id)
            if wired is None:
                continue
            inputs_out[inp["name"]] = [str(wired[0]), wired[1]]
            connected_names.add(inp["name"])

        widget_iter = iter(node.get("widgets_values", []) or [])
        for name in ordered_names:
            if name in connected_names:
                continue
            spec = required.get(name) or optional.get(name)
            if spec is None:
                continue
            try:
                val = next(widget_iter)
            except StopIteration:
                break
            inputs_out[name] = val
            opts: dict = {}
            if isinstance(spec, (list, tuple)) and len(spec) >= 2 and isinstance(spec[1], dict):
                opts = spec[1]
            if opts.get("control_after_generate") or opts.get("control_after_generation"):
                try:
                    next(widget_iter)
                except StopIteration:
                    pass

        api[node_id] = {"class_type": cls, "inputs": inputs_out}
    if skipped:
        print(f"  _editor_to_api: skipped {len(skipped)} nodes: {skipped}")
    return api


@app.cls(
    image=comfy_image,
    gpu="H100",
    volumes={"/models": models_volume},
    secrets=[aws_secret],
    timeout=1200,
    scaledown_window=180,
    min_containers=0,
)
class StickerWorker:
    """Single-job ComfyUI worker. One subprocess per container, one
    inference per call. Same lifecycle pattern as comfyui-pid's
    EnvmapWorker."""

    @modal.enter()
    def startup(self) -> None:
        sys.path.insert(0, "/app")
        self.output_dir = Path("/app/output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.comfy_dir = Path("/app/ComfyUI")
        self.comfy_output_dir = self.comfy_dir / "output"
        self.comfy_output_dir.mkdir(parents=True, exist_ok=True)

        # Persistent JIT cache on the volume.
        cache_root = Path("/models/.cache")
        for sub in ("torch_inductor", "triton", "huggingface", "sage"):
            (cache_root / sub).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                              str(cache_root / "torch_inductor"))
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
        os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
        os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))

        # Symlink models from volume into ComfyUI/models/.
        comfy_models = self.comfy_dir / "models"
        comfy_models.mkdir(parents=True, exist_ok=True)
        volume_models = Path("/models")
        for subdir in ("diffusion_models", "vae", "clip", "text_encoders",
                       "loras", "upscale_models"):
            src = volume_models / subdir
            dst = comfy_models / subdir
            if not src.exists():
                continue
            if dst.is_symlink():
                continue
            if dst.is_dir():
                shutil.rmtree(str(dst))
            os.symlink(str(src), str(dst))

        # Load workflow once. The upstream LoRA author ships ComfyUI editor
        # format (`nodes` array); _editor_to_api below converts it on first
        # request, after ComfyUI is up and /object_info is queryable.
        with open("/app/workflow/api.json", "r", encoding="utf-8") as f:
            self.workflow_editor = json.load(f)
        self.workflow_template = None  # populated after ComfyUI starts

        # Launch ComfyUI with the four-flag stack we validated on the
        # text-to-env worker (msg-4138). --highvram is OK on H100 but
        # would OOM on L40S.
        self.comfy_addr = "127.0.0.1"
        self.comfy_port = 8188
        print("Launching ComfyUI ...")
        self.comfy_proc = subprocess.Popen(
            ["python", "main.py",
             "--listen", self.comfy_addr,
             "--port", str(self.comfy_port),
             "--use-sage-attention",
             "--highvram",
             "--enable-triton-backend",
             "--fast",
             ],
            cwd=str(self.comfy_dir),
        )

        import urllib.request
        status_url = f"http://{self.comfy_addr}:{self.comfy_port}/system_stats"
        timeout_sec = int(os.getenv("COMFY_STARTUP_TIMEOUT", "600"))
        start = time.time()
        while time.time() - start < timeout_sec:
            try:
                with urllib.request.urlopen(status_url) as r:
                    if r.status == 200:
                        print("ComfyUI ready.")
                        return
            except (URLError, ConnectionResetError, OSError):
                time.sleep(1)
            if self.comfy_proc.poll() is not None:
                raise RuntimeError(
                    f"ComfyUI exited during startup "
                    f"(rc={self.comfy_proc.returncode})."
                )
        self.comfy_proc.kill()
        raise TimeoutError(f"ComfyUI did not start within {timeout_sec}s.")

    @modal.exit()
    def shutdown(self) -> None:
        proc = getattr(self, "comfy_proc", None)
        if proc is not None:
            print("Shutting down ComfyUI ...")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    @modal.method()
    def run(
        self,
        state_json: str,
        prompt: str,
        seed: int,
        uuid: str,
        sticker_filename: str | None = None,
        sticker_pose: dict | None = None,
        stickers: list | None = None,
        negative_prompt: str = "text, worst quality, blurry, ugly",
    ) -> dict:
        """Run one sticker-outpaint inference.

        Args:
            state_json: Full top-level state document (see STICKER_SCHEMA.md §2).
            prompt: Positive prompt (the LoRA expects the "Fill the green
                    spaces ..." style — see EXPLORATION-JOURNAL.md §3).
            seed: KSampler seed.
            uuid: Identifier baked into S3 key.

        Returns:
            {status, uuid, panorama_url, timings, per_class_timings}.
        """
        import urllib.request
        import websocket

        t_start = time.time()
        timings: dict[str, float] = {}

        for f in self.comfy_output_dir.rglob("*"):
            if f.is_file():
                try:
                    f.unlink()
                except OSError:
                    pass

        t0 = time.time()
        if self.workflow_template is None:
            print("Converting editor-format workflow to API format ...")
            with urllib.request.urlopen(
                f"http://{self.comfy_addr}:{self.comfy_port}/object_info",
                timeout=60,
            ) as r:
                object_info = json.loads(r.read())
            self.workflow_template = _editor_to_api(self.workflow_editor, object_info)
            print(f"  converted {len(self.workflow_template)} nodes")
        workflow = json.loads(json.dumps(self.workflow_template))

        # Patch user-controllable inputs by node id (API format = dict keyed by id).
        # node 70 PanoramaStickers.state_json
        if STATE_JSON_NODE_ID in workflow:
            workflow[STATE_JSON_NODE_ID]["inputs"]["state_json"] = state_json
        # node 71 PanoramaCutout shares the same state document
        if "71" in workflow and workflow["71"]["class_type"] == "PanoramaCutout":
            workflow["71"]["inputs"]["state_json"] = state_json
        # node 31 KSampler.seed
        if KSAMPLER_NODE_ID in workflow:
            workflow[KSAMPLER_NODE_ID]["inputs"]["seed"] = int(seed)
        # node 6 CLIPTextEncode (positive).text
        if POSITIVE_PROMPT_NODE_ID in workflow:
            workflow[POSITIVE_PROMPT_NODE_ID]["inputs"]["text"] = prompt

        # Sticker injection. `stickers` (preferred for >1) is a list of
        # `{filename, pose}` dicts that we chain through extra PanoramaStickers
        # nodes — each takes the previous chain step's `cond_erp` as its
        # `bg_erp`, so by the time the original node 70 runs it sees the
        # other stickers already composited onto the canvas. The legacy
        # single-sticker pair `(sticker_filename, sticker_pose)` is still
        # honored and gets prepended to the list.
        stickers_chain: list[dict] = []
        if sticker_filename and sticker_pose:
            stickers_chain.append({"filename": sticker_filename, "pose": sticker_pose})
        if stickers:
            stickers_chain.extend(stickers)

        if stickers_chain and STATE_JSON_NODE_ID in workflow:
            base_node = workflow[STATE_JSON_NODE_ID]
            base_widgets = {
                "output_preset": base_node["inputs"].get("output_preset", 2048),
                "coverage": base_node["inputs"].get("coverage", 360),
                "bg_color": base_node["inputs"].get("bg_color", "#00ff00"),
                "state_json": base_node["inputs"].get("state_json", "{}"),
                "fps": base_node["inputs"].get("fps", 24),
            }
            # Build envelope helper
            def envelope_for(pose: dict) -> str:
                env = {
                    "kind": "pano_sticker_state",
                    "version": 1,
                    "pose": {
                        "yaw_deg": float(pose["yaw_deg"]),
                        "pitch_deg": float(pose["pitch_deg"]),
                        "roll_deg": float(pose.get("roll_deg", 0.0)),
                        "hFOV_deg": float(pose["hFOV_deg"]),
                    },
                }
                if "source_aspect" in pose:
                    env["source_aspect"] = float(pose["source_aspect"])
                return json.dumps(env)

            prev_cond_erp_ref: list | None = None
            # All chain entries EXCEPT the last get new node ids; the last
            # one wires into the existing node 70 so the downstream KSampler
            # pipeline is unchanged.
            for i, s in enumerate(stickers_chain[:-1]):
                load_id = f"95{i:02d}"
                stick_id = f"96{i:02d}"
                workflow[load_id] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": s["filename"]},
                }
                inputs = dict(base_widgets)
                inputs["sticker_image"] = [load_id, 0]
                inputs["sticker_state"] = envelope_for(s["pose"])
                if prev_cond_erp_ref is not None:
                    inputs["bg_erp"] = prev_cond_erp_ref
                workflow[stick_id] = {
                    "class_type": "PanoramaStickers",
                    "inputs": inputs,
                }
                prev_cond_erp_ref = [stick_id, 0]

            # Last sticker -> wire into the original node 70.
            last = stickers_chain[-1]
            last_load_id = "9099"
            workflow[last_load_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": last["filename"]},
            }
            base_node["inputs"]["sticker_image"] = [last_load_id, 0]
            base_node["inputs"]["sticker_state"] = envelope_for(last["pose"])
            if prev_cond_erp_ref is not None:
                base_node["inputs"]["bg_erp"] = prev_cond_erp_ref
            print(f"  injected {len(stickers_chain)}-sticker chain "
                  f"({[s['filename'] for s in stickers_chain]})")

        timings["patch_workflow"] = time.time() - t0

        server = f"{self.comfy_addr}:{self.comfy_port}"
        client_id = str(_uuid.uuid4())
        ws = websocket.create_connection(
            f"ws://{server}/ws?clientId={client_id}", timeout=900,
        )
        payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8")
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"http://{server}/prompt", data=payload),
                timeout=60,
            ) as resp:
                prompt_id = json.loads(resp.read())["prompt_id"]
        except urllib.error.HTTPError as http_err:
            body = ""
            try:
                body = http_err.read().decode("utf-8", errors="replace")[:3000]
            except Exception:
                pass
            ws.close()
            try:
                with open("/app/output/last_workflow_api.json", "w") as wfdbg:
                    json.dump(workflow, wfdbg, indent=2)
            except Exception:
                pass
            return {
                "status": "ERROR", "uuid": uuid,
                "error": f"submit HTTP {http_err.code}: {body}",
            }
        except Exception as exc:
            ws.close()
            return {"status": "ERROR", "uuid": uuid, "error": f"submit failed: {exc}"}

        print(f"Submitted prompt_id={prompt_id}, waiting ...")

        t0 = time.time()
        node_timings: list[dict] = []
        current_node_id: str | None = None
        current_node_start: float | None = None
        try:
            while True:
                raw = ws.recv()
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                data = msg.get("data", {})
                if mtype == "executing" and data.get("prompt_id") == prompt_id:
                    next_node_id = data.get("node")
                    if current_node_id is not None and current_node_start is not None:
                        cls_type = (workflow.get(current_node_id, {})
                                    .get("class_type", "?"))
                        node_timings.append({
                            "node_id": current_node_id,
                            "class_type": cls_type,
                            "elapsed_s": round(time.time() - current_node_start, 3),
                        })
                    if next_node_id is None:
                        current_node_id = None
                        current_node_start = None
                    else:
                        current_node_id = str(next_node_id)
                        current_node_start = time.time()
                elif mtype == "execution_success" and data.get("prompt_id") == prompt_id:
                    break
                elif mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                    err = data.get("exception_message", "unknown error")
                    ws.close()
                    return {"status": "ERROR", "uuid": uuid,
                            "error": f"workflow error: {err}"}
        except Exception as exc:
            ws.close()
            return {"status": "ERROR", "uuid": uuid, "error": f"ws error: {exc}"}
        finally:
            ws.close()
        timings["comfy_execute"] = time.time() - t0
        node_timings.sort(key=lambda x: x["elapsed_s"], reverse=True)

        # Find the SaveImage output.
        with urllib.request.urlopen(
            f"http://{server}/history/{prompt_id}", timeout=30,
        ) as r:
            history = json.loads(r.read())
        outputs = history.get(prompt_id, {}).get("outputs", {})
        save_outputs = outputs.get(SAVE_IMAGE_NODE_ID, {})
        images = save_outputs.get("images") or []
        if not images:
            return {"status": "ERROR", "uuid": uuid,
                    "error": "no SaveImage output produced",
                    "history_outputs_keys": list(outputs.keys())}
        entry = images[0]
        src = self.comfy_output_dir / entry.get("subfolder", "") / entry["filename"]
        if not src.is_file():
            return {"status": "ERROR", "uuid": uuid,
                    "error": f"output file missing: {src}"}

        staged = self.output_dir / "panorama.png"
        if staged.exists():
            staged.unlink()
        shutil.copyfile(str(src), str(staged))

        t0 = time.time()
        url = _upload_to_s3(staged, uuid)
        timings["upload"] = time.time() - t0
        timings["total"] = time.time() - t_start

        per_class: dict[str, float] = {}
        for nt in node_timings:
            per_class[nt["class_type"]] = per_class.get(nt["class_type"], 0) + nt["elapsed_s"]
        per_class_sorted = sorted(per_class.items(), key=lambda kv: kv[1], reverse=True)
        print("  [per-class wall time]")
        for cls, total in per_class_sorted[:12]:
            print(f"    {cls:<28} {total:6.1f}s")

        print(f"Done. panorama -> {url}")
        return {
            "status": "OK",
            "uuid": uuid,
            "panorama_url": url,
            "timings": timings,
            "node_timings": node_timings,
            "per_class_timings": dict(per_class_sorted),
        }


# ---------------------------------------------------------------------------
# S3 upload helper — same contract as comfyui-pid's _upload_to_s3
# ---------------------------------------------------------------------------

def _upload_to_s3(local_file: Path, uuid: str) -> str:
    import boto3
    from botocore.config import Config

    access_key = os.environ.get("VP_CLOUD_RUNNER_ACCESS_KEY")
    secret_key = os.environ.get("VP_CLOUD_RUNNER_SECRET")
    if not access_key or not secret_key:
        raise RuntimeError(
            "VP_CLOUD_RUNNER_ACCESS_KEY / VP_CLOUD_RUNNER_SECRET missing — "
            "check studiotwin-aws Modal secret."
        )

    key = f"{S3_PREFIX}/{uuid}/{local_file.name}"
    s3 = boto3.client(
        "s3",
        region_name="eu-west-1",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
    )
    s3.upload_file(
        Filename=str(local_file),
        Bucket=S3_BUCKET,
        Key=key,
        ExtraArgs={"ContentType": "image/png"},
    )
    return s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": S3_BUCKET, "Key": key},
        ExpiresIn=7 * 24 * 3600,
    )
