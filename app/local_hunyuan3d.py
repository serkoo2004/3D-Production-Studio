"""100% Local Hunyuan3D-2 Pro (1.1B), Multi-View (1.1B), and Mini Turbo Engine (4GB VRAM Safe)."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
HF_CACHE_DIR = MODELS_ROOT / "huggingface"
HY3D_CACHE_DIR = MODELS_ROOT / "hy3dgen"
U2NET_CACHE_DIR = MODELS_ROOT / "u2net"

for _d in (MODELS_ROOT, HF_CACHE_DIR, HY3D_CACHE_DIR, U2NET_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HY3DGEN_MODELS", str(HY3D_CACHE_DIR))
os.environ.setdefault("U2NET_HOME", str(U2NET_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

for _engine_candidate in (
    PROJECT_ROOT / "engines" / "Hunyuan3D-2",
    PROJECT_ROOT / "engines",
    PROJECT_ROOT,
):
    if (_engine_candidate / "hy3dgen").exists():
        if str(_engine_candidate) not in sys.path:
            sys.path.insert(0, str(_engine_candidate))
        break

MODEL_PRO_2_0 = "hunyuan2_pro"
MODEL_MV_2_0 = "hunyuan2_mv"
MODEL_MINI_TURBO = "hunyuan2_mini"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    MODEL_PRO_2_0: {
        "label": "Hunyuan3D-2.0 Pro (1.1B — Maksimum Tek-Foto Kalitesi)",
        "repo": "tencent/Hunyuan3D-2",
        "subfolder": "hunyuan3d-dit-v2-0",
        "vae_subfolder": None,
        "use_flashvdm": False,
        "default_steps": 30,
        "default_octree": 320,
        "default_chunks": 14000,
        "size_gb": "~4.7 GB",
    },
    MODEL_MV_2_0: {
        "label": "Hunyuan3D-2MV Çoklu Açı (1.1B — Ön + Sol + Arka + Sağ)",
        "repo": "tencent/Hunyuan3D-2mv",
        "subfolder": "hunyuan3d-dit-v2-mv",
        "vae_subfolder": None,
        "use_flashvdm": False,
        "default_steps": 30,
        "default_octree": 256,
        "default_chunks": 6000,
        "size_gb": "~4.7 GB",
    },
    MODEL_MINI_TURBO: {
        "label": "Hunyuan3D-2mini Turbo (0.6B — Hızlı Taslak)",
        "repo": "tencent/Hunyuan3D-2mini",
        "subfolder": "hunyuan3d-dit-v2-mini-turbo",
        "vae_subfolder": "hunyuan3d-vae-v2-mini-turbo",
        "use_flashvdm": True,
        "default_steps": 10,
        "default_octree": 256,
        "default_chunks": 8000,
        "size_gb": "~4.0 GB",
    },
}

QUALITY_HIGH = "Yüksek Kalite (Önerilen — Hızlı & Detaylı)"
QUALITY_ULTRA = "Ultra Detay (Maksimum Geometri)"
QUALITY_MODES = (QUALITY_HIGH, QUALITY_ULTRA)

_PIPELINE_LOCK = threading.Lock()
_CACHED_PIPELINE: Any = None
_CACHED_MODEL_KEY: str | None = None
_CACHED_DTYPE: torch.dtype | None = None
_REMBG_SESSIONS: dict[str, Any] = {}
_VRAM_CAP_APPLIED = False


def _apply_vram_safety_cap() -> None:
    """Cap PyTorch CUDA memory on <=6.5GB GPUs so Windows DWM never freezes."""
    global _VRAM_CAP_APPLIED
    if _VRAM_CAP_APPLIED or not torch.cuda.is_available():
        return
    try:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb <= 6.5:
            torch.cuda.set_per_process_memory_fraction(0.80, 0)
        _VRAM_CAP_APPLIED = True
    except Exception:
        pass


def get_gpu_status() -> dict[str, Any]:
    """Return structured CUDA / hardware status for UI and backend."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        return {
            "cuda": True,
            "name": name,
            "vram_gb": vram_gb,
            "badge": f"GPU Hazır: {name} ({vram_gb:.1f} GB VRAM)",
        }
    return {
        "cuda": False,
        "name": "CPU",
        "vram_gb": 0.0,
        "badge": "CPU Modu (NVIDIA CUDA GPU bulunamadı)",
    }


def _strip_outer_screenshot_frame(img: Image.Image) -> Image.Image:
    """Crop uniform dark/solid outer browser screenshot chrome before object segmentation."""
    rgb = np.asarray(img.convert("RGB"))
    h, w, _ = rgb.shape
    if h < 64 or w < 64:
        return img

    # Check if outer edge pixels are nearly uniform (screenshot frame / dark margin)
    edge_samples = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    edge_median = np.median(edge_samples, axis=0)
    diff = np.linalg.norm(rgb.astype(np.float32) - edge_median.astype(np.float32), axis=-1)
    non_bg = diff > 14.0
    if float(non_bg.mean()) < 0.02 or float(non_bg.mean()) > 0.96:
        return img

    ys, xs = np.where(non_bg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Only crop if outer frame occupies a meaningful margin
    if y0 > 8 or x0 > 8 or (h - y1) > 8 or (w - x1) > 8:
        pad = 6
        y0 = max(0, y0 - pad)
        x0 = max(0, x0 - pad)
        y1 = min(h, y1 + pad)
        x1 = min(w, x1 + pad)
        return img.crop((x0, y0, x1, y1))
    return img


def _clean_alpha_watermarks(rgba: Image.Image) -> Image.Image:
    """Keep primary object components and drop tiny detached watermarks/badges like 'Visit site'."""
    arr = np.asarray(rgba.convert("RGBA")).copy()
    alpha = arr[..., 3]
    fg = alpha > 120
    if int(fg.sum()) < 64:
        return rgba

    labeled, num_features = ndimage.label(fg)
    if num_features <= 1:
        return rgba

    sizes = ndimage.sum(fg, labeled, range(1, num_features + 1))
    max_area = float(np.max(sizes))
    main_label = int(np.argmax(sizes)) + 1

    # Compute bounding box of the primary object
    my, mx = np.where(labeled == main_label)
    my0, my1 = int(my.min()), int(my.max())
    mx0, mx1 = int(mx.min()), int(mx.max())
    diag = float(np.hypot(my1 - my0, mx1 - mx0))

    keep_mask = labeled == main_label
    for lbl in range(1, num_features + 1):
        if lbl == main_label:
            continue
        area = float(sizes[lbl - 1])
        # Secondary parts (e.g. disconnected pestle or lid) must be substantial (>= 4% of main object)
        # and not stranded in a far corner watermark zone
        if area >= max_area * 0.04:
            cy, cx = ndimage.center_of_mass(labeled == lbl)
            in_expanded_box = (
                (my0 - diag * 0.25) <= cy <= (my1 + diag * 0.25)
                and (mx0 - diag * 0.25) <= cx <= (mx1 + diag * 0.25)
            )
            if in_expanded_box:
                keep_mask |= labeled == lbl

    arr[~keep_mask, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def _fallback_corner_cutout(img: Image.Image) -> Image.Image:
    """Corner-color alpha cutout fallback when rembg models are unavailable."""
    rgb_img = img.convert("RGB")
    arr = np.asarray(rgb_img)
    h, w, _ = arr.shape
    patch = max(6, min(h, w) // 25)
    corners = np.concatenate(
        [
            arr[:patch, :patch].reshape(-1, 3),
            arr[:patch, -patch:].reshape(-1, 3),
            arr[-patch:, :patch].reshape(-1, 3),
            arr[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(corners, axis=0)
    dist = np.linalg.norm(arr.astype(np.float32) - bg_rgb.astype(np.float32), axis=-1)
    border_vals = np.concatenate([dist[0, :], dist[-1, :], dist[:, 0], dist[:, -1]])
    thresh = max(18.0, float(np.percentile(border_vals, 98)) + 6.0)
    mask = dist > thresh
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1)

    alpha = (mask.astype(np.uint8) * 255)[..., None]
    rgba = np.concatenate([arr, alpha], axis=-1)
    return _clean_alpha_watermarks(Image.fromarray(rgba, mode="RGBA"))


def _get_rembg_session(model_name: str):
    """Get or create a cached CPU-only rembg session."""
    from rembg import new_session

    if model_name not in _REMBG_SESSIONS:
        _REMBG_SESSIONS[model_name] = new_session(
            model_name, providers=["CPUExecutionProvider"]
        )
    return _REMBG_SESSIONS[model_name]


def prepare_rgba_input(
    image_path: str,
    save_preview_path: str | Path | None = None,
) -> Image.Image:
    """Strip screenshot chrome, segment object cleanly on CPU, and remove corner watermarks."""
    with Image.open(image_path) as src:
        img = src.copy()

    if img.mode == "RGBA":
        alpha = np.asarray(img)[..., 3]
        border_alpha = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
        if float(np.mean(border_alpha < 30)) > 0.7 and int(np.sum(alpha > 200)) > 100:
            cleaned = _clean_alpha_watermarks(img)
            if save_preview_path:
                cleaned.save(save_preview_path, format="PNG")
            return cleaned

    cropped = _strip_outer_screenshot_frame(img)
    rgba: Image.Image | None = None

    for seg_model in ("isnet-general-use", "u2net"):
        try:
            from rembg import remove

            session = _get_rembg_session(seg_model)
            cutout = remove(cropped.convert("RGB"), session=session)
            if isinstance(cutout, Image.Image):
                cand = _clean_alpha_watermarks(cutout.convert("RGBA"))
                alpha = np.asarray(cand)[..., 3]
                if int(np.sum(alpha > 128)) > 100:
                    rgba = cand
                    break
        except Exception:
            continue

    if rgba is None:
        rgba = _fallback_corner_cutout(cropped)

    if save_preview_path:
        Path(save_preview_path).parent.mkdir(parents=True, exist_ok=True)
        rgba.save(save_preview_path, format="PNG")

    return rgba


def _has_cached_submodel(repo: str, sub: str) -> bool:
    """Check whether config.yaml and model.fp16.safetensors exist in HY3D or HF cache."""
    direct = HY3D_CACHE_DIR / repo / sub / "model.fp16.safetensors"
    if direct.exists() and (direct.parent / "config.yaml").exists():
        return True
    repo_slug = f"models--{repo.replace('/', '--')}"
    hf_snapshots = HF_CACHE_DIR / "hub" / repo_slug / "snapshots"
    if hf_snapshots.exists():
        for snap in hf_snapshots.iterdir():
            if (snap / sub / "model.fp16.safetensors").exists() and (snap / sub / "config.yaml").exists():
                return True
    return False


def is_model_cached(model_key: str) -> bool:
    """Return True if all required fp16 safetensors files for a Hunyuan3D model are cached."""
    spec = MODEL_SPECS.get(model_key)
    if not spec:
        return False
    if not _has_cached_submodel(spec["repo"], spec["subfolder"]):
        return False
    vae_sub = spec.get("vae_subfolder")
    if vae_sub and not _has_cached_submodel(spec["repo"], vae_sub):
        return False
    return True


def _ensure_lean_weights(
    model_key: str,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> None:
    """Download only lean fp16 safetensors + config.yaml (skipping redundant .ckpt files)."""
    spec = MODEL_SPECS[model_key]
    repo = spec["repo"]
    needed_subs = [spec["subfolder"]]
    if spec.get("vae_subfolder"):
        needed_subs.append(spec["vae_subfolder"])

    missing = [sub for sub in needed_subs if not _has_cached_submodel(repo, sub)]
    if not missing:
        return

    if progress_cb:
        progress_cb(
            "download",
            8,
            f"{spec['label']} ağırlıkları indiriliyor ({spec['size_gb']}, ilk seferde)...",
        )

    from huggingface_hub import snapshot_download

    target_dir = HY3D_CACHE_DIR / repo
    target_dir.mkdir(parents=True, exist_ok=True)
    patterns: list[str] = []
    for sub in missing:
        patterns.extend([f"{sub}/config.yaml", f"{sub}/model.fp16.safetensors"])

    snapshot_download(
        repo_id=repo,
        allow_patterns=patterns,
        local_dir=str(target_dir),
    )


def _move_tensors(obj: Any, device: str | torch.device, dtype: torch.dtype | None = None) -> Any:
    """Recursively move nested tensor structures to target device/dtype."""
    if isinstance(obj, torch.Tensor):
        if dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=dtype)
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: _move_tensors(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors(v, device, dtype) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors(v, device, dtype) for v in obj)
    return obj


def _slice_cond(obj: Any, idx: int) -> Any:
    """Extract batch element idx from nested conditioning dict for sequential batch=1 CFG."""
    if isinstance(obj, torch.Tensor):
        return obj[idx : idx + 1]
    if isinstance(obj, dict):
        return {k: _slice_cond(v, idx) for k, v in obj.items()}
    return obj


def _clear_cuda_memory() -> None:
    """Release Python/PyTorch tensors and clear CUDA allocator cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_cached_pipeline() -> None:
    """Free the currently cached Hunyuan3D pipeline from RAM/VRAM."""
    global _CACHED_PIPELINE, _CACHED_MODEL_KEY, _CACHED_DTYPE
    _CACHED_PIPELINE = None
    _CACHED_MODEL_KEY = None
    _CACHED_DTYPE = None
    _clear_cuda_memory()


def load_hunyuan3d_pipeline(
    model_key: str = MODEL_PRO_2_0,
    force_cpu: bool = False,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> tuple[Any, str, torch.dtype]:
    """Load and cache the selected Hunyuan3D pipeline on CPU to preserve GPU VRAM."""
    global _CACHED_PIPELINE, _CACHED_MODEL_KEY, _CACHED_DTYPE

    if model_key not in MODEL_SPECS:
        model_key = MODEL_PRO_2_0

    spec = MODEL_SPECS[model_key]
    use_cuda = torch.cuda.is_available() and not force_cpu
    if use_cuda:
        _apply_vram_safety_cap()
    exec_device = "cuda" if use_cuda else "cpu"
    exec_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )

    with _PIPELINE_LOCK:
        if (
            _CACHED_PIPELINE is not None
            and _CACHED_MODEL_KEY == model_key
            and _CACHED_DTYPE == exec_dtype
        ):
            return _CACHED_PIPELINE, exec_device, exec_dtype

        # Free previous model from system RAM before loading another 1.1B model
        if _CACHED_PIPELINE is not None:
            unload_cached_pipeline()

        _ensure_lean_weights(model_key, progress_cb=progress_cb)

        if progress_cb:
            progress_cb("load", 18, f"{spec['label']} belleğe yükleniyor...")

        from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            spec["repo"],
            subfolder=spec["subfolder"],
            device="cpu",
            dtype=exec_dtype,
            use_safetensors=True,
        )

        if spec["use_flashvdm"]:
            try:
                pipeline.enable_flashvdm(
                    enabled=True,
                    adaptive_kv_selection=True,
                    topk_mode="mean",
                    mc_algo="mc",
                    replace_vae=True,
                )
            except Exception:
                pass

        pipeline.to("cpu", dtype=exec_dtype)
        _CACHED_PIPELINE = pipeline
        _CACHED_MODEL_KEY = model_key
        _CACHED_DTYPE = exec_dtype
        return _CACHED_PIPELINE, exec_device, exec_dtype


def download_hunyuan3d_weights(
    model_key: str = MODEL_PRO_2_0,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> str:
    """Pre-download weights for a Hunyuan3D model and CPU segmenter into local cache."""
    if model_key not in MODEL_SPECS:
        model_key = MODEL_PRO_2_0
    _ensure_lean_weights(model_key, progress_cb=progress_cb)
    pipeline, exec_device, _ = load_hunyuan3d_pipeline(model_key=model_key, progress_cb=progress_cb)
    del pipeline
    for seg_model in ("isnet-general-use", "u2net"):
        try:
            _get_rembg_session(seg_model)
            break
        except Exception:
            continue
    return f"{MODEL_SPECS[model_key]['label']} ağırlıkları hazır (cihaz: {exec_device})."


def _select_best_single_view(
    prepared_views: dict[str, Image.Image],
) -> tuple[str, Image.Image]:
    """Choose the cleanest, unclipped, richest 3D view when multi-view inputs conflict."""
    best_tag = next(iter(prepared_views.keys()))
    best_score = -1e9
    struct = ndimage.generate_binary_structure(2, 1)

    for tag, rgba in prepared_views.items():
        arr = np.asarray(rgba.convert("RGBA"))
        alpha = arr[..., 3]
        fg = alpha > 120
        area = float(np.sum(fg))
        if area < 64.0:
            continue

        rgb = arr[..., :3].astype(np.float32)
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        luma_std = float(np.std(luma[fg])) / 64.0

        border_fg = np.concatenate(
            [fg[:2, :].ravel(), fg[-2:, :].ravel(), fg[:, :2].ravel(), fg[:, -2:].ravel()]
        )
        border_touch = float(np.mean(border_fg))

        eroded = ndimage.binary_erosion(fg, structure=struct)
        perim = float(np.sum(fg ^ eroded))
        circularity = min(1.0, (4.0 * np.pi * area) / (perim * perim + 1e-6))

        score = (
            (1.0 - circularity)
            + luma_std
            - (3.0 * border_touch)
            + (0.10 if tag == "front" else 0.0)
        )
        if score > best_score:
            best_score = score
            best_tag = tag

    return best_tag, prepared_views[best_tag]


def _check_sdf_boundary_clean(
    pipeline: Any,
    latents: torch.Tensor,
    exec_device: str,
    exec_dtype: torch.dtype,
) -> tuple[bool, float]:
    """Query the 8 outer corners of the unit cube in ~50ms to catch inverted/noise cubes."""
    corners = torch.tensor(
        [
            [
                [x, y, z]
                for x in (-0.95, 0.95)
                for y in (-0.95, 0.95)
                for z in (-0.95, 0.95)
            ]
        ],
        device=exec_device,
        dtype=exec_dtype,
    )
    pipeline.vae.to(exec_device, dtype=exec_dtype)
    lat_dec = pipeline.vae(1.0 / pipeline.vae.scale_factor * latents)
    logits = pipeline.vae.geo_decoder(queries=corners, latents=lat_dec)
    max_corner = float(logits.float().max().item())
    del lat_dec, logits, corners
    return (max_corner < -0.05), max_corner


@torch.inference_mode()
def generate_hunyuan3d_mesh(
    image_path: str | None = None,
    view_images: dict[str, str] | None = None,
    model_key: str = MODEL_PRO_2_0,
    quality_mode: str = QUALITY_HIGH,
    steps: int | None = None,
    octree_resolution: int | None = None,
    guidance_scale: float = 5.5,
    seed: int = 42,
    cutout_preview_dir: Path | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Run 4GB-VRAM stage-offloaded Hunyuan3D Pro / Multi-View / Mini generation."""
    from hy3dgen.shapegen.pipelines import retrieve_timesteps

    t0 = time.perf_counter()
    if model_key not in MODEL_SPECS:
        model_key = MODEL_PRO_2_0
    spec = MODEL_SPECS[model_key]

    if progress_cb:
        progress_cb("segment", 5, "Görsel kenarlıkları ve arka plan temizleniyor...")

    cutout_preview_path = ""
    views: dict[str, str] = {}
    if model_key == MODEL_MV_2_0:
        raw_views = view_images or ({"front": image_path} if image_path else {})
        views = {k: v for k, v in raw_views.items() if v}
        if not views:
            raise ValueError("Çoklu açı üretimi için en az 1 görsel gerekli.")
        if len(views) == 1:
            only_path = next(iter(views.values()))
            return generate_hunyuan3d_mesh(
                image_path=only_path,
                model_key=MODEL_PRO_2_0,
                quality_mode=quality_mode,
                steps=steps,
                octree_resolution=octree_resolution,
                guidance_scale=guidance_scale,
                seed=seed,
                cutout_preview_dir=cutout_preview_dir,
                progress_cb=progress_cb,
            )
        prepared_input: Any = {}
        for idx, (tag, vpath) in enumerate(views.items()):
            p_out = (
                (cutout_preview_dir / f"cutout_{tag}_{int(time.time())}.png")
                if (cutout_preview_dir and idx == 0)
                else None
            )
            prepared_input[tag] = prepare_rgba_input(vpath, save_preview_path=p_out)
            if p_out and not cutout_preview_path:
                cutout_preview_path = str(p_out)
    else:
        if not image_path:
            raise ValueError("Girdi görseli belirtilmedi.")
        p_out = (
            (cutout_preview_dir / f"cutout_{int(time.time())}.png")
            if cutout_preview_dir
            else None
        )
        prepared_input = prepare_rgba_input(image_path, save_preview_path=p_out)
        if p_out:
            cutout_preview_path = str(p_out)

    pipeline, exec_device, exec_dtype = load_hunyuan3d_pipeline(
        model_key=model_key, progress_cb=progress_cb
    )

    inf_steps = int(steps) if steps else int(spec["default_steps"])
    if octree_resolution:
        octree_res = int(octree_resolution)
    elif quality_mode == QUALITY_ULTRA:
        octree_res = 380 if model_key != MODEL_MINI_TURBO else 320
    else:
        octree_res = int(spec["default_octree"])
    num_chunks = int(spec["default_chunks"])

    use_cuda = exec_device == "cuda"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if use_cuda
        else 0.0
    )
    sequential_cfg = use_cuda and vram_gb <= 6.5

    if use_cuda:
        _clear_cuda_memory()
        torch.cuda.reset_peak_memory_stats()

    auto_rescued_view = ""
    rescue_view_path = ""
    with _PIPELINE_LOCK:
        do_cfg = guidance_scale >= 0 and not (
            hasattr(pipeline.model, "guidance_embed")
            and pipeline.model.guidance_embed is True
        )

        # Stage 1: Image conditioning
        if progress_cb:
            progress_cb("condition", 24, "Görüntü öznitelikleri çıkarılıyor (DINOv2/CLIP)...")

        cond_inputs = pipeline.prepare_image(prepared_input)
        img_tensor = cond_inputs.pop("image").to(device=exec_device, dtype=exec_dtype)
        cond_inputs = _move_tensors(cond_inputs, exec_device, exec_dtype)

        pipeline.device = torch.device(exec_device)
        pipeline.dtype = exec_dtype
        pipeline.conditioner.to(exec_device, dtype=exec_dtype)
        cond = pipeline.encode_cond(
            image=img_tensor,
            additional_cond_inputs=cond_inputs,
            do_classifier_free_guidance=do_cfg,
            dual_guidance=False,
        )
        batch_size = img_tensor.shape[0]
        pipeline.conditioner.to("cpu")
        del img_tensor, cond_inputs
        _clear_cuda_memory()

        # Stage 2: DiT Flow Matching Diffusion (with sequential batch=1 CFG on <=6GB GPUs)
        sigmas = np.linspace(0, 1, inf_steps)
        timesteps, _ = retrieve_timesteps(
            pipeline.scheduler,
            inf_steps,
            exec_device,
            sigmas=sigmas,
        )
        generator = torch.Generator(device=exec_device).manual_seed(int(seed))
        latents = pipeline.prepare_latents(batch_size, exec_dtype, exec_device, generator)

        guidance = None
        if getattr(pipeline.model, "guidance_embed", False) is True:
            guidance = torch.tensor(
                [guidance_scale] * batch_size, device=exec_device, dtype=exec_dtype
            )

        cond_pos = _slice_cond(cond, 0) if (do_cfg and sequential_cfg) else None
        cond_neg = _slice_cond(cond, 1) if (do_cfg and sequential_cfg) else None

        pipeline.model.to(exec_device, dtype=exec_dtype)
        total_steps = len(timesteps)
        for step_idx, t in enumerate(timesteps):
            if do_cfg and sequential_cfg:
                ts_one = t.expand(batch_size).to(
                    latents.dtype
                ) / pipeline.scheduler.config.num_train_timesteps
                noise_pred_cond = pipeline.model(
                    latents, ts_one, cond_pos, guidance=guidance
                )
                noise_pred_uncond = pipeline.model(
                    latents, ts_one, cond_neg, guidance=guidance
                )
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_cond - noise_pred_uncond
                )
            else:
                latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
                ts_batch = t.expand(latent_model_input.shape[0]).to(
                    latents.dtype
                ) / pipeline.scheduler.config.num_train_timesteps
                noise_pred = pipeline.model(
                    latent_model_input, ts_batch, cond, guidance=guidance
                )
                if do_cfg:
                    noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (
                        noise_pred_cond - noise_pred_uncond
                    )

            latents = pipeline.scheduler.step(noise_pred, t, latents).prev_sample

            if sequential_cfg and model_key == MODEL_MV_2_0 and ((step_idx + 1) % 5 == 0):
                torch.cuda.empty_cache()

            if progress_cb:
                pct = 28 + int(50 * (step_idx + 1) / max(total_steps, 1))
                progress_cb(
                    "diffusion",
                    pct,
                    f"3D geometri örülüyor (Adım {step_idx + 1}/{total_steps})...",
                )

        pipeline.model.to("cpu")
        del cond, cond_pos, cond_neg, guidance, timesteps
        _clear_cuda_memory()

        # Pre-MC 50ms SDF corner check: catch inverted / noise-cube multi-view collapses before meshing
        is_clean, _max_corner = _check_sdf_boundary_clean(
            pipeline, latents, exec_device, exec_dtype
        )
        if (
            not is_clean
            and model_key == MODEL_MV_2_0
            and isinstance(prepared_input, dict)
            and len(prepared_input) >= 2
        ):
            pipeline.vae.to("cpu")
            del latents
            _clear_cuda_memory()
            best_tag, _best_img = _select_best_single_view(prepared_input)
            auto_rescued_view = best_tag
            rescue_view_path = views.get(best_tag, "")

        if not rescue_view_path:
            # Stage 3: ShapeVAE Decode + Marching Cubes with automatic 4GB OOM recovery
            if progress_cb:
                progress_cb(
                    "decode",
                    82,
                    f"Yüzey ağı çözülüyor (Octree {octree_res})...",
                )

            outputs = None
            used_octree = octree_res
            try:
                pipeline.vae.to(exec_device, dtype=exec_dtype)
                outputs = pipeline._export(
                    latents,
                    output_type="trimesh",
                    box_v=1.01,
                    mc_level=0.0,
                    num_chunks=num_chunks,
                    octree_resolution=used_octree,
                    mc_algo="mc",
                    enable_pbar=False,
                )
            except torch.cuda.OutOfMemoryError:
                pipeline.vae.to("cpu")
                _clear_cuda_memory()
                used_octree = min(256, octree_res)
                try:
                    pipeline.vae.to(exec_device, dtype=exec_dtype)
                    outputs = pipeline._export(
                        latents,
                        output_type="trimesh",
                        box_v=1.01,
                        mc_level=0.0,
                        num_chunks=4000,
                        octree_resolution=used_octree,
                        mc_algo="mc",
                        enable_pbar=False,
                    )
                except torch.cuda.OutOfMemoryError:
                    pipeline.vae.to("cpu", dtype=torch.float32)
                    latents_cpu = latents.to("cpu", dtype=torch.float32)
                    _clear_cuda_memory()
                    outputs = pipeline._export(
                        latents_cpu,
                        output_type="trimesh",
                        box_v=1.01,
                        mc_level=0.0,
                        num_chunks=4000,
                        octree_resolution=used_octree,
                        mc_algo="mc",
                        enable_pbar=False,
                    )
                    pipeline.vae.to(dtype=exec_dtype)
            finally:
                pipeline.vae.to("cpu")
                del latents
                _clear_cuda_memory()

    if rescue_view_path:
        if progress_cb:
            progress_cb(
                "rescue",
                30,
                f"Çoklu açılar çelişti — bozuk küp engellendi, en net açı ({auto_rescued_view}) ile Hunyuan3D-2.0 Pro (1.1B) çalıştırılıyor...",
            )
        unload_cached_pipeline()
        rescued_mesh, rescued_tele = generate_hunyuan3d_mesh(
            image_path=rescue_view_path,
            model_key=MODEL_PRO_2_0,
            quality_mode=quality_mode,
            steps=steps,
            octree_resolution=octree_resolution,
            guidance_scale=guidance_scale,
            seed=seed,
            cutout_preview_dir=cutout_preview_dir,
            progress_cb=progress_cb,
        )
        rescued_tele["auto_rescued_view"] = auto_rescued_view
        rescued_tele["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return rescued_mesh, rescued_tele

    mesh = outputs[0] if isinstance(outputs, list) else outputs
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) < 12:
        raise RuntimeError(f"{spec['label']} geçerli bir 3D mesh üretemedi.")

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
        "octree_resolution": used_octree,
        "model_key": model_key,
        "cutout_path": cutout_preview_path,
        "auto_rescued_view": auto_rescued_view,
    }
    return mesh, telemetry
