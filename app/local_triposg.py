"""100% Local TripoSG (1.5B Rectified Flow SDF) Engine optimized for 4GB VRAM GPUs."""

from __future__ import annotations

import gc
import os
import sys
import threading
import types
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import trimesh
from PIL import Image

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from app import local_hunyuan3d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
TRIPOSG_CACHE_DIR = MODELS_ROOT / "triposg" / "VAST-AI" / "TripoSG"
TRIPOSG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

TRIPOSG_ENGINE_DIR = PROJECT_ROOT / "engines" / "TripoSG"
if TRIPOSG_ENGINE_DIR.exists() and str(TRIPOSG_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(TRIPOSG_ENGINE_DIR))

# Provide lightweight stub for optional `diso` package if not compiled;
# we use hierarchical_extract_geometry (skimage.measure.marching_cubes).
if "diso" not in sys.modules:
    try:
        import diso  # type: ignore # noqa: F401
    except ImportError:
        _diso_stub = types.ModuleType("diso")

        class _DiffDMCPlaceholder:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise ImportError("diso CUDA uzantısı yüklü değil; hierarchical MC kullanın.")

        _diso_stub.DiffDMC = _DiffDMCPlaceholder  # type: ignore[attr-defined]
        sys.modules["diso"] = _diso_stub

_TRIPOSG_LOCK = threading.Lock()
_CACHED_TRIPOSG: Any = None


def is_triposg_cached() -> bool:
    """Return True if VAST-AI/TripoSG weights are present locally."""
    return (
        (TRIPOSG_CACHE_DIR / "model_index.json").exists()
        and (TRIPOSG_CACHE_DIR / "transformer").exists()
        and (TRIPOSG_CACHE_DIR / "vae").exists()
    )


def ensure_triposg_weights(
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> Path:
    """Download VAST-AI/TripoSG model weights into models/triposg if not cached."""
    if is_triposg_cached():
        return TRIPOSG_CACHE_DIR

    if progress_cb:
        progress_cb(
            "download",
            8,
            "TripoSG 1.5B SDF ağırlıkları indiriliyor (~4.0 GB, yalnızca ilk seferde)...",
        )

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="VAST-AI/TripoSG",
        local_dir=str(TRIPOSG_CACHE_DIR),
    )
    return TRIPOSG_CACHE_DIR


def unload_triposg_pipeline() -> None:
    """Free cached TripoSG pipeline from RAM/VRAM."""
    global _CACHED_TRIPOSG
    _CACHED_TRIPOSG = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_triposg_pipeline(
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> tuple[Any, str, torch.dtype]:
    """Load TripoSGPipeline in float16 with 4GB-VRAM sequential CPU offloading."""
    global _CACHED_TRIPOSG

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        local_hunyuan3d._apply_vram_safety_cap()
    exec_device = "cuda" if use_cuda else "cpu"
    exec_dtype = torch.float16 if use_cuda else torch.float32

    with _TRIPOSG_LOCK:
        if _CACHED_TRIPOSG is not None:
            return _CACHED_TRIPOSG, exec_device, exec_dtype

        # Free Hunyuan3D pipeline from RAM to keep 16GB host memory comfortable
        local_hunyuan3d.unload_cached_pipeline()
        weights_dir = ensure_triposg_weights(progress_cb=progress_cb)

        if progress_cb:
            progress_cb("load", 18, "TripoSG 1.5B SDF belleğe yükleniyor...")

        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        pipe = TripoSGPipeline.from_pretrained(
            str(weights_dir),
            torch_dtype=exec_dtype,
        )
        pipe.to("cpu")
        _CACHED_TRIPOSG = pipe
        return _CACHED_TRIPOSG, exec_device, exec_dtype


def download_triposg_weights(
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> str:
    """Pre-download TripoSG 1.5B weights and verify pipeline loading."""
    pipe, exec_device, _ = load_triposg_pipeline(progress_cb=progress_cb)
    del pipe
    return f"TripoSG 1.5B SDF ağırlıkları yerel önbelleğe alındı ({TRIPOSG_CACHE_DIR}, cihaz: {exec_device})."


@torch.inference_mode()
def generate_triposg_mesh(
    image_path: str,
    steps: int = 35,
    guidance_scale: float = 7.0,
    hierarchical_depth: int = 8,
    seed: int = 42,
    cutout_preview_dir: Path | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Run TripoSG 1.5B SDF reconstruction safely under 4GB VRAM with sequential offload."""
    from triposg.inference_utils import hierarchical_extract_geometry
    from triposg.pipelines.pipeline_triposg import retrieve_timesteps

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("segment", 5, "Görsel kenarlıkları ve arka plan temizleniyor...")

    p_out = (
        (cutout_preview_dir / f"cutout_triposg_{int(time.time())}.png")
        if cutout_preview_dir
        else None
    )
    rgba = local_hunyuan3d.prepare_rgba_input(image_path, save_preview_path=p_out)
    # TripoSG expects clean white-composited RGB on PIL image
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb_for_tripo = Image.alpha_composite(white_bg, rgba).convert("RGB")

    pipe, exec_device, exec_dtype = load_triposg_pipeline(progress_cb=progress_cb)
    use_cuda = exec_device == "cuda"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if use_cuda
        else 0.0
    )

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with _TRIPOSG_LOCK:
        # Stage 1: DINOv2 Image Encoder
        if progress_cb:
            progress_cb("condition", 24, "TripoSG DINOv2 öznitelikleri çıkarılıyor...")

        pipe.image_encoder_dinov2.to(exec_device, dtype=exec_dtype)
        pos_embeds, neg_embeds = pipe.encode_image(rgb_for_tripo, exec_device, 1)
        pipe.image_encoder_dinov2.to("cpu")
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # Stage 2: 1.5B Rectified Flow Transformer
        # On <= 6.5GB VRAM GPUs, use accelerate sequential CPU offload + batch=1 CFG
        do_cfg = guidance_scale > 1.0
        timesteps, inf_steps = retrieve_timesteps(pipe.scheduler, int(steps), exec_device)
        num_channels = pipe.transformer.config.in_channels
        generator = torch.Generator(device=exec_device).manual_seed(int(seed))
        latents = pipe.prepare_latents(
            1, 2048, num_channels, exec_dtype, exec_device, generator
        )

        offload_hook = None
        use_seq_offload = use_cuda and vram_gb <= 6.5
        if use_seq_offload:
            from accelerate import cpu_offload_with_hook

            _, offload_hook = cpu_offload_with_hook(pipe.transformer, exec_device)
        else:
            pipe.transformer.to(exec_device, dtype=exec_dtype)

        try:
            total_steps = len(timesteps)
            for step_idx, t in enumerate(timesteps):
                if do_cfg and use_seq_offload:
                    ts_one = t.expand(1)
                    noise_pos = pipe.transformer(
                        latents, ts_one, encoder_hidden_states=pos_embeds, return_dict=False
                    )[0]
                    noise_neg = pipe.transformer(
                        latents, ts_one, encoder_hidden_states=neg_embeds, return_dict=False
                    )[0]
                    noise_pred = noise_neg + guidance_scale * (noise_pos - noise_neg)
                elif do_cfg:
                    latent_in = torch.cat([latents] * 2)
                    embeds_in = torch.cat([neg_embeds, pos_embeds], dim=0)
                    ts_in = t.expand(2)
                    noise_out = pipe.transformer(
                        latent_in, ts_in, encoder_hidden_states=embeds_in, return_dict=False
                    )[0]
                    n_uncond, n_cond = noise_out.chunk(2)
                    noise_pred = n_uncond + guidance_scale * (n_cond - n_uncond)
                else:
                    ts_one = t.expand(1)
                    noise_pred = pipe.transformer(
                        latents, ts_one, encoder_hidden_states=pos_embeds, return_dict=False
                    )[0]

                latents = pipe.scheduler.step(
                    noise_pred, t, latents, return_dict=False
                )[0]

                if progress_cb:
                    pct = 28 + int(52 * (step_idx + 1) / max(total_steps, 1))
                    progress_cb(
                        "diffusion",
                        pct,
                        f"TripoSG SDF akışı hesaplanıyor (Adım {step_idx + 1}/{total_steps})...",
                    )
        finally:
            if offload_hook is not None:
                offload_hook.offload()
                offload_hook.remove()
            pipe.transformer.to("cpu")
            del pos_embeds, neg_embeds, timesteps
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        # Stage 3: Chunked Hierarchical SDF Decoding (4GB VRAM safe)
        dense_depth = 7
        hier_depth = max(dense_depth, min(9, int(hierarchical_depth)))
        if progress_cb:
            progress_cb(
                "decode",
                84,
                f"TripoSG SDF yüzeyi çıkarılıyor (Derinlik {2 ** hier_depth}³)...",
            )

        pipe.vae.to(exec_device, dtype=exec_dtype)
        try:
            def chunked_geometric_func(pts: torch.Tensor) -> torch.Tensor:
                n = pts.shape[1]
                chunk_size = 16000
                out = torch.empty((1, n, 1), dtype=exec_dtype, device=exec_device)
                for start in range(0, n, chunk_size):
                    end = min(start + chunk_size, n)
                    sub = pts[:, start:end, :]
                    out[:, start:end, :] = pipe.vae.decode(latents, sampled_points=sub).sample
                return out

            output = hierarchical_extract_geometry(
                chunked_geometric_func,
                torch.device(exec_device),
                bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
                dense_octree_depth=dense_depth,
                hierarchical_octree_depth=hier_depth,
                band_threshold=0.90,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            hier_depth = 8

            def fallback_chunked_func(pts: torch.Tensor) -> torch.Tensor:
                n = pts.shape[1]
                chunk_size = 10000
                out = torch.empty((1, n, 1), dtype=exec_dtype, device=exec_device)
                for start in range(0, n, chunk_size):
                    end = min(start + chunk_size, n)
                    sub = pts[:, start:end, :]
                    out[:, start:end, :] = pipe.vae.decode(latents, sampled_points=sub).sample
                return out

            output = hierarchical_extract_geometry(
                fallback_chunked_func,
                torch.device(exec_device),
                bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
                dense_octree_depth=7,
                hierarchical_octree_depth=8,
                band_threshold=0.90,
            )
        finally:
            pipe.vae.to("cpu")
            del latents
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

    verts, faces = output[0]
    if verts is None or faces is None or len(faces) < 12:
        raise RuntimeError("TripoSG geçerli bir 3D mesh üretemedi.")

    mesh = trimesh.Trimesh(verts.astype(np.float32), np.ascontiguousarray(faces))
    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if use_cuda else 0.0
    )
    device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    telemetry = {
        "elapsed_sec": elapsed,
        "peak_vram_gb": peak_vram_gb,
        "device_name": device_label,
        "steps": inf_steps,
        "octree_resolution": 2 ** hier_depth,
        "model_key": "triposg_pro",
        "cutout_path": str(p_out) if p_out else "",
    }
    return mesh, telemetry
