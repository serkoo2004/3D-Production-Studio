"""FastAPI Web Server for Local 3D Production & Geometry Studio."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import (
    backend_bridge,
    cloud_image_generators,
    local_hunyuan3d,
    local_triposg,
    template_customizer,
)

STATIC_DIR = PROJECT_ROOT / "app" / "static"
UPLOADS_DIR = backend_bridge.INPUT_IMAGES_DIR / "uploads"
TEMPLATES_DIR = backend_bridge.TEMPLATES_DIR
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_MESH_EXTS = {".stl", ".3mf", ".obj", ".glb", ".gltf"}


def _compute_build_stamp() -> int:
    """Compute latest modification timestamp across app/*.py and app/static/*."""
    latest = 0
    for root in (PROJECT_ROOT / "app", STATIC_DIR):
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    try:
                        latest = max(latest, int(p.stat().st_mtime))
                    except OSError:
                        pass
    return latest


STUDIO_BUILD_STAMP = _compute_build_stamp()

app = FastAPI(title="3D Üretim ve Geometri Stüdyosu")


@app.middleware("http")
async def _no_cache_static_middleware(request: Request, call_next: Any) -> Any:
    """Prevent stale browser caching of index.html, app.js, and app.css."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(backend_bridge.OUTPUT_MODELS_DIR)), name="outputs")
app.mount("/inputs", StaticFiles(directory=str(backend_bridge.INPUT_IMAGES_DIR)), name="inputs")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


class ModelDownloadRequest(BaseModel):
    model_id: str


class SettingsUpdateRequest(BaseModel):
    openai_key: str = ""
    gemini_key: str = ""
    comfyui_url: str = "http://127.0.0.1:8188"


def _to_web_url(path_str: str) -> str:
    """Convert a local path inside output_models or input_images into a /outputs or /inputs URL."""
    if not path_str:
        return ""
    p = Path(path_str).resolve()
    try:
        rel = p.relative_to(backend_bridge.OUTPUT_MODELS_DIR.resolve())
        return "/outputs/" + rel.as_posix()
    except ValueError:
        pass
    try:
        rel = p.relative_to(backend_bridge.INPUT_IMAGES_DIR.resolve())
        return "/inputs/" + rel.as_posix()
    except ValueError:
        return ""


def _safe_filename(name: str, fallback: str = "image.png") -> str:
    """Sanitize uploaded filenames for safe Windows storage."""
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name or fallback).name).strip("._")
    return clean or fallback


def _resolve_template_by_id(template_id: str) -> str | None:
    """Resolve an inspected template ID strictly inside TEMPLATES_DIR."""
    clean_id = re.sub(r"[^a-fA-F0-9]", "", template_id or "")
    if len(clean_id) < 6:
        return None
    base_dir = TEMPLATES_DIR.resolve()
    for cand in sorted(base_dir.glob(f"{clean_id}_*")):
        if cand.name.endswith("_preview.glb"):
            continue
        if cand.is_file() and cand.suffix.lower() in ALLOWED_MESH_EXTS:
            return str(cand)
    return None


def _get_models_cache_list() -> list[dict[str, Any]]:
    """Return local AI 3D model inventory and download status."""
    return [
        {
            "id": backend_bridge.ENGINE_HUNYUAN_PRO,
            "name": "Hunyuan3D-2.0 Pro (1.1B)",
            "desc": "En yüksek tek-fotoğraf kalitesi, derin oyuklar ve kusursuz yüzeyler.",
            "size_gb": "~4.7 GB",
            "cached": local_hunyuan3d.is_model_cached(local_hunyuan3d.MODEL_PRO_2_0),
        },
        {
            "id": backend_bridge.ENGINE_TRIPOSG_PRO,
            "name": "TripoSG 1.5B SDF",
            "desc": "Yüksek keskinlikte Rectified Flow SDF rekonstrüksiyonu.",
            "size_gb": "~4.0 GB",
            "cached": local_triposg.is_triposg_cached(),
        },
        {
            "id": backend_bridge.ENGINE_HUNYUAN_MV,
            "name": "Hunyuan3D-2MV Çoklu Açı (1.1B)",
            "desc": "Ön + Sol + Arka + Sağ (2–4 fotoğraf) ile 360° tam doğruluk.",
            "size_gb": "~4.7 GB",
            "cached": local_hunyuan3d.is_model_cached(local_hunyuan3d.MODEL_MV_2_0),
        },
        {
            "id": backend_bridge.ENGINE_HUNYUAN_MINI,
            "name": "Hunyuan3D-2mini Turbo (0.6B)",
            "desc": "Hızlı taslak ve önizleme (~13 sn).",
            "size_gb": "~4.0 GB",
            "cached": local_hunyuan3d.is_model_cached(local_hunyuan3d.MODEL_MINI_TURBO),
        },
    ]


def _set_job(job_id: str, **updates: Any) -> None:
    """Thread-safe job state update."""
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)


@app.get("/")
async def index() -> FileResponse:
    """Serve the single-page studio interface."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def api_health() -> JSONResponse:
    """Lightweight health and build stamp endpoint for launcher hot-reload detection."""
    return JSONResponse(
        {
            "ok": True,
            "build_stamp": STUDIO_BUILD_STAMP,
            "pid": os.getpid(),
        }
    )


@app.get("/api/status")
async def api_status() -> JSONResponse:
    """Return GPU hardware telemetry, engine catalog, model cache state, and history."""
    settings = cloud_image_generators.load_settings()
    return JSONResponse(
        {
            "build_stamp": STUDIO_BUILD_STAMP,
            "gpu": local_hunyuan3d.get_gpu_status(),
            "engines": list(backend_bridge.ENGINE_CATALOG.values()),
            "models": _get_models_cache_list(),
            "settings": {
                "openai_configured": bool(settings.get("OPENAI_API_KEY")),
                "gemini_configured": bool(settings.get("GEMINI_API_KEY")),
                "comfyui_url": settings.get("COMFYUI_URL", "http://127.0.0.1:8188"),
            },
            "history": backend_bridge.load_history(),
        }
    )


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str) -> JSONResponse:
    """Poll background job progress."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="İşlem bulunamadı.")
        return JSONResponse(dict(job))


@app.post("/api/template/inspect")
async def api_template_inspect(template_file: UploadFile = File(...)) -> JSONResponse:
    """Inspect a 3D mold/template mesh (STL/3MF/OBJ/GLB), preserve 1:1 mm dimensions, and create GLB preview."""
    if not template_file.filename:
        raise HTTPException(status_code=400, detail="Kalıp dosyası adı boş.")
    ext = Path(template_file.filename).suffix.lower()
    if ext not in ALLOWED_MESH_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Desteklenen kalıp dosya türleri: .STL, .3MF, .OBJ, .GLB",
        )
    raw = await template_file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Yüklenen kalıp dosyası boş.")

    tpl_id = uuid.uuid4().hex[:12]
    safe_name = _safe_filename(template_file.filename, "template.stl")
    saved_path = TEMPLATES_DIR / f"{tpl_id}_{safe_name}"
    saved_path.write_bytes(raw)

    preview_glb = TEMPLATES_DIR / f"{tpl_id}_preview.glb"
    try:
        info = template_customizer.inspect_template_mesh(saved_path, preview_glb)
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        preview_glb.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        {
            "template_id": tpl_id,
            "template_filename": template_file.filename,
            "dimensions_mm": info["dimensions_mm"],
            "face_count": info["face_count"],
            "vertex_count": info["vertex_count"],
            "is_watertight": info["is_watertight"],
            "detected_side": info["detected_side"],
            "detected_side_label": info["detected_side_label"],
            "preview_glb_url": _to_web_url(info["preview_glb_path"]),
        }
    )


@app.post("/api/generate")
async def api_generate(
    front_image: UploadFile | None = File(default=None),
    left_image: UploadFile | None = File(default=None),
    back_image: UploadFile | None = File(default=None),
    right_image: UploadFile | None = File(default=None),
    template_file: UploadFile | None = File(default=None),
    template_id: str = Form(default=""),
    design_mesh_file: UploadFile | None = File(default=None),
    prompt_tr: str = Form(default=""),
    concept_provider: str = Form(default="local_upload"),
    concept_model: str = Form(default=""),
    engine: str = Form(default=backend_bridge.ENGINE_SMART_AUTO),
    quality_mode: str = Form(default=local_hunyuan3d.QUALITY_HIGH),
    steps: int | None = Form(default=None),
    octree_resolution: int | None = Form(default=None),
    target_size_mm: float = Form(default=80.0),
    target_width_mm: str = Form(default=""),
    target_height_mm: str = Form(default=""),
    base_cut_mm: float = Form(default=0.8),
    multicolor_ams: bool = Form(default=True),
    max_colors: int = Form(default=4),
    use_ai_vision: bool = Form(default=True),
    template_apply_mode: str = Form(default="inlay"),
    template_surface_side: str = Form(default="auto"),
    template_fit_mode: str = Form(default="smart_center"),
    template_extract_mode: str = Form(default="auto"),
    template_scale_pct: float = Form(default=68.0),
    template_depth_mm: float = Form(default=0.8),
    template_offset_x_mm: float = Form(default=0.0),
    template_offset_y_mm: float = Form(default=0.0),
    template_rotation_deg: float = Form(default=0.0),
    template_invert: bool = Form(default=False),
    template_multipart_3mf: bool = Form(default=True),
) -> JSONResponse:
    """Start an asynchronous single-view, multi-view, text-to-3D, or 3D-template customization job."""
    stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    saved_views: dict[str, str] = {}

    for tag, up in (
        ("front", front_image),
        ("left", left_image),
        ("back", back_image),
        ("right", right_image),
    ):
        if up is not None and up.filename:
            raw = await up.read()
            if raw:
                out_p = UPLOADS_DIR / f"{stamp}_{tag}_{_safe_filename(up.filename)}"
                out_p.write_bytes(raw)
                saved_views[tag] = str(out_p)

    # Resolve uploaded or pre-inspected 3D template mesh
    resolved_template_path: str | None = None
    if template_file is not None and template_file.filename:
        t_ext = Path(template_file.filename).suffix.lower()
        if t_ext not in ALLOWED_MESH_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Desteklenen kalıp dosya türleri: .STL, .3MF, .OBJ, .GLB",
            )
        t_raw = await template_file.read()
        if t_raw:
            tpl_out = TEMPLATES_DIR / f"{stamp}_tpl_{_safe_filename(template_file.filename, 'template.stl')}"
            tpl_out.write_bytes(t_raw)
            resolved_template_path = str(tpl_out)
    elif template_id:
        resolved_template_path = _resolve_template_by_id(template_id)

    # Optional 3D design mesh file (e.g., attaching an existing 3D emblem/sculpture onto a case)
    resolved_design_mesh_path: str | None = None
    if design_mesh_file is not None and design_mesh_file.filename:
        d_ext = Path(design_mesh_file.filename).suffix.lower()
        if d_ext not in ALLOWED_MESH_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Desteklenen 3D tasarım dosyası türleri: .STL, .3MF, .OBJ, .GLB",
            )
        d_raw = await design_mesh_file.read()
        if d_raw:
            dm_out = TEMPLATES_DIR / f"{stamp}_dmesh_{_safe_filename(design_mesh_file.filename, 'design.stl')}"
            dm_out.write_bytes(d_raw)
            resolved_design_mesh_path = str(dm_out)

    clean_prompt = (prompt_tr or "").strip()
    if resolved_template_path:
        has_design_source = (
            bool(saved_views)
            or bool(resolved_design_mesh_path)
            or (concept_provider in ("gemini", "openai") and bool(clean_prompt))
        )
        if not has_design_source:
            raise HTTPException(
                status_code=400,
                detail="3D kalıba uygulanacak tasarım için fotoğraf/logo, 3D tasarım dosyası yükleyin veya Gemini/OpenAI ile prompt yazın.",
            )
    else:
        if concept_provider == "local_upload" and not saved_views:
            raise HTTPException(
                status_code=400,
                detail="Lütfen en az bir fotoğraf yükleyin veya metinden konsept üretimi için Gemini/OpenAI seçin.",
            )
        if concept_provider in ("gemini", "openai") and not clean_prompt and not saved_views:
            raise HTTPException(
                status_code=400,
                detail="Lütfen Türkçe 3D model fikrinizi yazın.",
            )

    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "stage": "queued",
            "percent": 2,
            "message": "İşlem kuyruğa alındı...",
            "done": False,
            "error": None,
            "result": None,
        }

    def _progress(stage: str, pct: int, msg: str) -> None:
        _set_job(job_id, stage=stage, percent=int(pct), message=msg)

    def _worker() -> None:
        try:
            source_img_path = saved_views.get("front") or (
                next(iter(saved_views.values())) if saved_views else None
            )
            concept_meta: dict[str, Any] = {}
            if clean_prompt:
                title = clean_prompt[:48]
            elif resolved_template_path:
                title = f"{Path(resolved_template_path).stem} + Tasarım"
            elif source_img_path:
                title = Path(source_img_path).stem
            else:
                title = "3D Model"

            if concept_provider in ("gemini", "openai") and clean_prompt:
                _progress(
                    "concept",
                    6,
                    f"{'Google Gemini' if concept_provider == 'gemini' else 'OpenAI'} ile 3D referans görseli çiziliyor...",
                )
                if concept_provider == "openai":
                    c_res = cloud_image_generators.generate_concept_openai(
                        turkish_idea=clean_prompt,
                        image_model=concept_model or "gpt-image-2.5-sunburst",
                    )
                else:
                    c_res = cloud_image_generators.generate_concept_gemini(
                        turkish_idea=clean_prompt,
                        image_model=concept_model or "gemini-nano-banana-2.1",
                        reference_image_path=source_img_path,
                    )
                source_img_path = c_res.image_path
                saved_views["front"] = c_res.image_path
                concept_meta = {
                    "provider": c_res.provider,
                    "model_used": c_res.model_used,
                    "english_prompt": c_res.english_prompt,
                    "palette": c_res.palette,
                    "palette_markdown": c_res.palette_markdown,
                    "slicer_note_tr": c_res.slicer_note_tr,
                }

            if resolved_template_path:
                mesh_res = backend_bridge.generate_customized_template(
                    template_path=resolved_template_path,
                    design_image_path=source_img_path,
                    design_mesh_path=resolved_design_mesh_path,
                    apply_mode=template_apply_mode,
                    surface_side=template_surface_side,
                    fit_mode=template_fit_mode,
                    extract_mode=template_extract_mode,
                    design_scale_pct=float(template_scale_pct),
                    depth_mm=float(template_depth_mm),
                    offset_x_mm=float(template_offset_x_mm),
                    offset_y_mm=float(template_offset_y_mm),
                    rotation_deg=float(template_rotation_deg),
                    invert=bool(template_invert),
                    multipart_3mf=bool(template_multipart_3mf),
                    sculpture_engine=engine,
                    quality_mode=quality_mode,
                    progress_cb=_progress,
                )
            else:
                chosen_engine = engine
                if len(saved_views) >= 2 and chosen_engine != backend_bridge.ENGINE_HUNYUAN_MV:
                    chosen_engine = backend_bridge.ENGINE_HUNYUAN_MV

                def _parse_opt_mm(val: str) -> float | None:
                    s = (val or "").strip().replace(",", ".")
                    if not s:
                        return None
                    try:
                        f = float(s)
                        return f if f > 5.0 else None
                    except ValueError:
                        return None

                mesh_res = backend_bridge.generate_3d_from_image(
                    image_path=source_img_path,
                    view_images=saved_views if len(saved_views) >= 1 else None,
                    engine=chosen_engine,
                    target_size_mm=float(target_size_mm),
                    target_width_mm=_parse_opt_mm(target_width_mm),
                    target_height_mm=_parse_opt_mm(target_height_mm),
                    base_cut_mm=float(base_cut_mm),
                    quality_mode=quality_mode,
                    steps=steps,
                    octree_resolution=octree_resolution,
                    prompt_tr=clean_prompt,
                    multicolor_ams=bool(multicolor_ams),
                    max_colors=max(2, min(4, int(max_colors))),
                    use_ai_vision=bool(use_ai_vision),
                    progress_cb=_progress,
                )

            record = {
                "id": job_id,
                "title": title,
                "prompt_tr": clean_prompt,
                "created_at": time.strftime("%d.%m.%Y %H:%M"),
                "mode": "template_customizer" if resolved_template_path else "standard",
                "engine_id": mesh_res.engine_id,
                "engine_used": mesh_res.engine_used,
                "dimensions_mm": list(mesh_res.dimensions_mm),
                "face_count": mesh_res.face_count,
                "vertex_count": mesh_res.vertex_count,
                "is_watertight": mesh_res.is_watertight,
                "pla_grams": mesh_res.pla_grams,
                "telemetry": mesh_res.telemetry,
                "vision_plan": mesh_res.telemetry.get("vision_plan"),
                "ams_palette": mesh_res.telemetry.get("ams_palette", []),
                "input_url": _to_web_url(source_img_path or ""),
                "cutout_url": _to_web_url(mesh_res.cutout_path),
                "threemf_url": _to_web_url(mesh_res.threemf_path),
                "stl_url": _to_web_url(mesh_res.stl_path),
                "obj_url": _to_web_url(mesh_res.obj_path),
                "glb_url": _to_web_url(mesh_res.glb_path),
                "concept": concept_meta,
            }
            backend_bridge.append_history(record)
            _set_job(
                job_id,
                stage="done",
                percent=100,
                message="3D model (.3MF / .STL / .OBJ) hazır!",
                done=True,
                result=record,
            )
        except Exception as exc:
            _set_job(
                job_id,
                stage="error",
                percent=100,
                message=str(exc),
                done=True,
                error=str(exc),
            )

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.post("/api/models/download")
async def api_download_model(req: ModelDownloadRequest) -> JSONResponse:
    """Download a local 3D AI model in the background with live progress."""
    job_id = "dl_" + uuid.uuid4().hex[:10]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "stage": "download",
            "percent": 5,
            "message": f"{req.model_id} indirme başlatılıyor...",
            "done": False,
            "error": None,
            "result": None,
        }

    def _progress(stage: str, pct: int, msg: str) -> None:
        _set_job(job_id, stage=stage, percent=int(pct), message=msg)

    def _worker() -> None:
        try:
            if req.model_id == backend_bridge.ENGINE_TRIPOSG_PRO:
                msg = local_triposg.download_triposg_weights(progress_cb=_progress)
            elif req.model_id == backend_bridge.ENGINE_HUNYUAN_MV:
                msg = local_hunyuan3d.download_hunyuan3d_weights(
                    local_hunyuan3d.MODEL_MV_2_0, progress_cb=_progress
                )
            elif req.model_id == backend_bridge.ENGINE_HUNYUAN_MINI:
                msg = local_hunyuan3d.download_hunyuan3d_weights(
                    local_hunyuan3d.MODEL_MINI_TURBO, progress_cb=_progress
                )
            else:
                msg = local_hunyuan3d.download_hunyuan3d_weights(
                    local_hunyuan3d.MODEL_PRO_2_0, progress_cb=_progress
                )
            _set_job(
                job_id,
                stage="done",
                percent=100,
                message=msg,
                done=True,
                result={"models": _get_models_cache_list()},
            )
        except Exception as exc:
            _set_job(
                job_id,
                stage="error",
                percent=100,
                message=str(exc),
                done=True,
                error=str(exc),
            )

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.post("/api/settings")
async def api_save_settings(req: SettingsUpdateRequest) -> JSONResponse:
    """Save .env keys (preserving existing keys if blank) and verify API connections."""
    current = cloud_image_generators.load_settings()
    oai_key = req.openai_key.strip() or current.get("OPENAI_API_KEY", "")
    gem_key = req.gemini_key.strip() or current.get("GEMINI_API_KEY", "")
    comfy = req.comfyui_url.strip() or current.get("COMFYUI_URL", "http://127.0.0.1:8188")

    saved = cloud_image_generators.save_settings(oai_key, gem_key, comfy)
    oai_ok, oai_msg = cloud_image_generators.test_openai_connection(saved["OPENAI_API_KEY"])
    gem_ok, gem_msg = cloud_image_generators.test_gemini_connection(saved["GEMINI_API_KEY"])

    return JSONResponse(
        {
            "openai_ok": oai_ok,
            "openai_msg": oai_msg,
            "gemini_ok": gem_ok,
            "gemini_msg": gem_msg,
            "openai_configured": bool(saved["OPENAI_API_KEY"]),
            "gemini_configured": bool(saved["GEMINI_API_KEY"]),
        }
    )


@app.post("/api/open-folder")
async def api_open_folder() -> JSONResponse:
    """Open the output_models directory in Windows File Explorer."""
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(backend_bridge.OUTPUT_MODELS_DIR))
        return JSONResponse({"ok": True, "path": str(backend_bridge.OUTPUT_MODELS_DIR)})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/history/{item_id}")
async def api_delete_history(item_id: str) -> JSONResponse:
    """Delete a project entry from sidebar history."""
    items = backend_bridge.delete_history_item(item_id)
    return JSONResponse({"history": items})


def main() -> None:
    """Start Uvicorn server for the 3D Studio Web UI."""
    port = int(os.getenv("STUDIO_PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
