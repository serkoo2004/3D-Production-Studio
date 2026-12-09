"""3D Mesh Generation Bridge (TripoSG 1.5B, Hunyuan3D-2 Pro/MV/Mini, Local 2.5D Relief, .3MF Export)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests
import trimesh
from PIL import Image
from scipy import ndimage

from app import (
    export_3mf,
    local_hunyuan3d,
    local_triposg,
    multicolor_3d,
    template_customizer,
    vision_director,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_IMAGES_DIR = PROJECT_ROOT / "input_images"
OUTPUT_MODELS_DIR = PROJECT_ROOT / "output_models"
CUTOUTS_DIR = INPUT_IMAGES_DIR / "cutouts"
TEMPLATES_DIR = INPUT_IMAGES_DIR / "templates"
HISTORY_PATH = OUTPUT_MODELS_DIR / "history.json"

for _d in (INPUT_IMAGES_DIR, OUTPUT_MODELS_DIR, CUTOUTS_DIR, TEMPLATES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ENGINE_SMART_AUTO = "smart_auto"
ENGINE_TRIPOSG_PRO = "triposg_pro"
ENGINE_HUNYUAN_PRO = "hunyuan2_pro"
ENGINE_HUNYUAN_MV = "hunyuan2_mv"
ENGINE_HUNYUAN_MINI = "hunyuan2_mini"
ENGINE_LOCAL_RELIEF = "local_relief"
ENGINE_TEMPLATE_CUSTOMIZER = "template_customizer"

# Legacy aliases
ENGINE_HUNYUAN_LOCAL = ENGINE_HUNYUAN_PRO
ENGINE_HUNYUAN = ENGINE_HUNYUAN_PRO
ENGINE_TRIPOSG = ENGINE_TRIPOSG_PRO
ENGINE_LOCAL = ENGINE_LOCAL_RELIEF

ENGINE_CATALOG: dict[str, dict[str, str]] = {
    ENGINE_SMART_AUTO: {
        "id": ENGINE_SMART_AUTO,
        "name": "Akıllı Çok Renkli 3D (AI)",
        "badge": "Önerilen · 4 Renk AMS",
        "desc": "Fotoğrafı analiz eder, en uygun 3D/rölyef yapısını seçer, detayları oyar ve 4 renkli Bambu AMS .3MF üretir.",
    },
    ENGINE_HUNYUAN_PRO: {
        "id": ENGINE_HUNYUAN_PRO,
        "name": "Hunyuan3D-2.0 Pro (1.1B)",
        "badge": "En Yüksek Tek-Foto",
        "desc": "Tam 1.1B DiT + Full VAE — derin oyuklar ve pürüzsüz endüstriyel yüzeyler.",
    },
    ENGINE_TRIPOSG_PRO: {
        "id": ENGINE_TRIPOSG_PRO,
        "name": "TripoSG 1.5B SDF",
        "badge": "Keskin Detay",
        "desc": "1.5B Rectified Flow SDF — keskin kenarlar, sert yüzeyler ve katı topoloji.",
    },
    ENGINE_HUNYUAN_MV: {
        "id": ENGINE_HUNYUAN_MV,
        "name": "Hunyuan3D-2MV Çoklu Açı",
        "badge": "2–4 Fotoğraf",
        "desc": "Ön + Sol + Arka + Sağ fotoğraflardan sıfır tahmin hatalı tam 3D.",
    },
    ENGINE_HUNYUAN_MINI: {
        "id": ENGINE_HUNYUAN_MINI,
        "name": "Hunyuan3D-2mini Turbo",
        "badge": "Hızlı (~13 sn)",
        "desc": "0.6B Turbo FlashVDM — hızlı konsept doğrulama ve taslak üretim.",
    },
    ENGINE_LOCAL_RELIEF: {
        "id": ENGINE_LOCAL_RELIEF,
        "name": "Çok Renkli 3D Rölyef / Magnet",
        "badge": "4 Renk AMS · ~5 sn",
        "desc": "Düz Z=0 tabanlı, 4 ayrı Bambu AMS renk gövdeli yüksek detaylı 3D kabartma (kale, magnet, plaka).",
    },
}


@dataclass
class MeshGenerationResult:
    """Output files and FDM telemetry for a generated 3D print model."""

    threemf_path: str
    stl_path: str
    obj_path: str
    glb_path: str
    cutout_path: str
    engine_id: str
    engine_used: str
    status_message: str
    stats_markdown: str
    is_watertight: bool
    vertex_count: int
    face_count: int
    dimensions_mm: tuple[float, float, float]
    pla_grams: float
    telemetry: dict[str, Any]


def check_comfyui_status(comfyui_url: str, timeout: float = 2.5) -> tuple[bool, dict[str, Any]]:
    """Probe optional external ComfyUI server availability."""
    base_url = (comfyui_url or "http://127.0.0.1:8188").strip().rstrip("/")
    info: dict[str, Any] = {"url": base_url, "online": False, "error": ""}
    try:
        resp = requests.get(f"{base_url}/system_stats", timeout=timeout)
        resp.raise_for_status()
        info["online"] = True
        return True, info
    except Exception as exc:
        info["error"] = str(exc)
        return False, info


def _extract_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment the isolated object for 2.5D relief generation."""
    h, w, _ = rgb.shape
    patch = max(6, min(h, w) // 25)
    corners = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, -patch:].reshape(-1, 3),
            rgb[-patch:, :patch].reshape(-1, 3),
            rgb[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_rgb.astype(np.float32), axis=-1)
    border_vals = np.concatenate([dist[0, :], dist[-1, :], dist[:, 0], dist[:, -1]])
    adaptive_thresh = max(18.0, float(np.percentile(border_vals, 98)) + 8.0)
    mask = dist > adaptive_thresh
    if mask.mean() < 0.01:
        mask = dist > 10.0
    if mask.mean() < 0.005:
        yy, xx = np.ogrid[:h, :w]
        mask = ((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2) <= (min(h, w) * 0.32) ** 2

    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1)

    labeled, num_features = ndimage.label(mask)
    if num_features > 1:
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        mask = labeled == (int(np.argmax(sizes)) + 1)

    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    changed = True
    while changed:
        changed = False
        diag_a = mask[:-1, :-1] & mask[1:, 1:] & (~mask[:-1, 1:]) & (~mask[1:, :-1])
        diag_b = (~mask[:-1, :-1]) & (~mask[1:, 1:]) & mask[:-1, 1:] & mask[1:, :-1]
        if np.any(diag_a):
            ys, xs = np.where(diag_a)
            mask[ys, xs + 1] = True
            changed = True
        if np.any(diag_b):
            ys, xs = np.where(diag_b)
            mask[ys, xs] = True
            changed = True

    return mask


def generate_local_watertight_mesh(
    image_path: str,
    target_size_mm: float = 80.0,
    relief_depth_mm: float = 18.0,
) -> trimesh.Trimesh:
    """Generate a guaranteed watertight manifold 2.5D relief solid locally."""
    with Image.open(image_path) as img:
        rgb_full = img.convert("RGB")
        max_grid = 160
        w0, h0 = rgb_full.size
        scale = max_grid / float(max(w0, h0))
        gw = max(32, int(round(w0 * scale)))
        gh = max(32, int(round(h0 * scale)))
        rgb = np.asarray(rgb_full.resize((gw, gh), Image.Resampling.LANCZOS))

    mask = _extract_foreground_mask(rgb)
    ys, xs = np.where(mask)
    y_min, y_max = max(0, int(ys.min()) - 2), min(gh, int(ys.max()) + 3)
    x_min, x_max = max(0, int(xs.min()) - 2), min(gw, int(xs.max()) + 3)

    mask = mask[y_min:y_max, x_min:x_max].copy()
    rgb_crop = rgb[y_min:y_max, x_min:x_max].astype(np.float32)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    rows, cols = mask.shape
    dist_inside = ndimage.distance_transform_edt(mask).astype(np.float32)
    max_dist = max(float(dist_inside.max()), 1.0)
    norm_dist = np.clip(dist_inside / max_dist, 0.0, 1.0)

    luma = (
        0.299 * rgb_crop[..., 0] + 0.587 * rgb_crop[..., 1] + 0.114 * rgb_crop[..., 2]
    ) / 255.0
    luma_smooth = ndimage.gaussian_filter(luma, sigma=1.1)
    grad_mag = np.hypot(*np.gradient(luma_smooth))
    seam_grooves = np.clip(grad_mag * 2.5, 0.0, 0.25)

    base_plinth = 0.22 * relief_depth_mm
    sculpt_height = (
        0.62 * (norm_dist ** 0.55) + 0.16 * luma_smooth - 0.10 * seam_grooves
    ) * relief_depth_mm
    pixel_height = np.where(mask, base_plinth + np.maximum(sculpt_height, 0.6), 0.0).astype(
        np.float32
    )
    pixel_height = ndimage.gaussian_filter(pixel_height, sigma=0.7)
    pixel_height = np.where(mask, np.maximum(pixel_height, base_plinth), 0.0)

    pad_h = np.pad(pixel_height, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    pad_m = np.pad(
        mask.astype(np.float32), ((1, 1), (1, 1)), mode="constant", constant_values=0.0
    )
    corner_sum = pad_h[:-1, :-1] + pad_h[:-1, 1:] + pad_h[1:, :-1] + pad_h[1:, 1:]
    corner_cnt = pad_m[:-1, :-1] + pad_m[:-1, 1:] + pad_m[1:, :-1] + pad_m[1:, 1:]
    z_top_grid = np.divide(
        corner_sum,
        np.maximum(corner_cnt, 1.0),
        out=np.zeros_like(corner_sum),
        where=corner_cnt > 0,
    )

    span_px = float(max(rows, cols))
    step_mm = target_size_mm / max(span_px, 1.0)

    vy, vx = np.mgrid[0 : rows + 1, 0 : cols + 1]
    x_coords = (vx.astype(np.float64) - cols / 2.0) * step_mm
    y_coords = ((rows - vy).astype(np.float64) - rows / 2.0) * step_mm

    n_grid = (rows + 1) * (cols + 1)
    top_verts = np.column_stack([x_coords.ravel(), y_coords.ravel(), z_top_grid.ravel()])
    bot_verts = np.column_stack(
        [x_coords.ravel(), y_coords.ravel(), np.zeros(n_grid, dtype=np.float64)]
    )
    vertices = np.vstack([top_verts, bot_verts])

    def tid(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return r * (cols + 1) + c

    def bid(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return n_grid + r * (cols + 1) + c

    ar, ac = np.where(mask)
    tl_t, tr_t = tid(ar, ac), tid(ar, ac + 1)
    bl_t, br_t = tid(ar + 1, ac), tid(ar + 1, ac + 1)
    tl_b, tr_b = bid(ar, ac), bid(ar, ac + 1)
    bl_b, br_b = bid(ar + 1, ac), bid(ar + 1, ac + 1)

    faces: list[np.ndarray] = [
        np.column_stack([tl_t, bl_t, br_t]),
        np.column_stack([tl_t, br_t, tr_t]),
        np.column_stack([tl_b, br_b, bl_b]),
        np.column_stack([tl_b, tr_b, br_b]),
    ]

    n_mask = mask & (~np.pad(mask[:-1, :], ((1, 0), (0, 0)), constant_values=False))
    nr, nc = np.where(n_mask)
    if len(nr):
        faces.append(np.column_stack([tid(nr, nc), tid(nr, nc + 1), bid(nr, nc + 1)]))
        faces.append(np.column_stack([tid(nr, nc), bid(nr, nc + 1), bid(nr, nc)]))

    s_mask = mask & (~np.pad(mask[1:, :], ((0, 1), (0, 0)), constant_values=False))
    sr, sc = np.where(s_mask)
    if len(sr):
        faces.append(
            np.column_stack([tid(sr + 1, sc), bid(sr + 1, sc + 1), tid(sr + 1, sc + 1)])
        )
        faces.append(
            np.column_stack([tid(sr + 1, sc), bid(sr + 1, sc), bid(sr + 1, sc + 1)])
        )

    w_mask = mask & (~np.pad(mask[:, :-1], ((0, 0), (1, 0)), constant_values=False))
    wr, wc = np.where(w_mask)
    if len(wr):
        faces.append(np.column_stack([tid(wr, wc), bid(wr + 1, wc), tid(wr + 1, wc)]))
        faces.append(np.column_stack([tid(wr, wc), bid(wr, wc), bid(wr + 1, wc)]))

    e_mask = mask & (~np.pad(mask[:, 1:], ((0, 0), (0, 1)), constant_values=False))
    er, ec = np.where(e_mask)
    if len(er):
        faces.append(
            np.column_stack([tid(er, ec + 1), tid(er + 1, ec + 1), bid(er + 1, ec + 1)])
        )
        faces.append(
            np.column_stack([tid(er, ec + 1), bid(er + 1, ec + 1), bid(er, ec + 1)])
        )

    all_faces = np.vstack(faces)
    mesh = trimesh.Trimesh(vertices=vertices, faces=all_faces, process=True)
    mesh.remove_unreferenced_vertices()
    return mesh


def _remove_small_floaters(mesh: trimesh.Trimesh, min_ratio: float = 0.01) -> trimesh.Trimesh:
    """Drop tiny disconnected noise components while preserving main geometry and cavities."""
    try:
        parts = mesh.split(only_watertight=False)
        if len(parts) <= 1:
            return mesh
        max_faces = max(len(p.faces) for p in parts)
        kept = [p for p in parts if len(p.faces) >= max(24, int(max_faces * min_ratio))]
        if not kept:
            return max(parts, key=lambda p: len(p.faces))
        if len(kept) == 1:
            return kept[0]
        return trimesh.util.concatenate(kept)
    except Exception:
        return mesh


def _is_collapsed_noise_cube(mesh: trimesh.Trimesh) -> bool:
    """Detect degenerate static-noise cube collapses (e.g., from mismatched Multi-View angles)."""
    try:
        if len(mesh.faces) < 1_400_000:
            return False
        ext = np.asarray(mesh.extents, dtype=np.float64)
        max_dim = float(np.max(ext))
        if max_dim <= 1e-6:
            return True
        aspect = float(np.min(ext)) / max_dim
        if aspect < 0.96:
            return False
        return float(mesh.area) > 6.5 * (max_dim ** 2)
    except Exception:
        return False


def _slice_flat_base_manifold(mesh: trimesh.Trimesh, cut_z: float) -> trimesh.Trimesh:
    """Slice bottom plane cleanly using Manifold3D (guaranteed watertight cap) with trimesh fallback."""
    try:
        import manifold3d as m3d

        m_in = m3d.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
        man = m3d.Manifold(m_in)
        if man.is_empty():
            raise ValueError("Empty input manifold")
        trimmed = man.trim_by_plane(normal=(0.0, 0.0, 1.0), origin_offset=float(cut_z))
        raw = trimmed.to_mesh()
        v = np.asarray(raw.vert_properties)[:, :3]
        f = np.asarray(raw.tri_verts)
        if len(v) >= 4 and len(f) >= 12:
            out = trimesh.Trimesh(vertices=v, faces=f, process=True)
            out.remove_unreferenced_vertices()
            if len(out.faces) >= 24:
                return out
    except Exception:
        pass

    try:
        sliced = trimesh.intersections.slice_mesh_plane(
            mesh=mesh,
            plane_normal=[0.0, 0.0, 1.0],
            plane_origin=[0.0, 0.0, float(cut_z)],
            cap=True,
        )
        if isinstance(sliced, trimesh.Trimesh) and len(sliced.faces) > 24:
            return sliced
    except Exception:
        pass
    return mesh


def _optimize_mesh_for_slicer(mesh: trimesh.Trimesh, max_faces: int = 260_000) -> trimesh.Trimesh:
    """Decimate oversized >260k-face meshes via quadric edge collapse without losing print detail."""
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                face_matrix=np.asarray(mesh.faces, dtype=np.int32),
            )
        )
        ms.apply_filter(
            "meshing_decimation_quadric_edge_collapse",
            targetfacenum=240_000,
            preservenormal=True,
            preservetopology=True,
            planarquadric=True,
        )
        cm = ms.current_mesh()
        dec = trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=True)
        dec.update_faces(dec.nondegenerate_faces())
        dec.update_faces(dec.unique_faces())
        dec.remove_unreferenced_vertices()
        trimesh.repair.fix_winding(dec)
        if not dec.is_watertight:
            trimesh.repair.fill_holes(dec)
        trimesh.repair.fix_normals(dec)
        if len(dec.faces) >= 100 and (dec.is_watertight or not mesh.is_watertight):
            return dec
    except Exception:
        pass
    return mesh


def postprocess_mesh_for_fdm(
    mesh: trimesh.Trimesh,
    target_size_mm: float = 80.0,
    target_width_mm: float | None = None,
    target_height_mm: float | None = None,
    base_cut_mm: float = 0.8,
    rotate_y_up_to_z_up: bool = False,
) -> trimesh.Trimesh:
    """Cavity-safe FDM refinement: clean floaters, manifold Z=0 flat base, exact mm scale, slicer-ready faces."""
    work = mesh.copy()
    if rotate_y_up_to_z_up:
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
        work.apply_transform(rot)

    work = _remove_small_floaters(work)
    work.merge_vertices()
    work.update_faces(work.nondegenerate_faces())
    work.update_faces(work.unique_faces())
    work.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(work)
    trimesh.repair.fix_inversion(work)
    if not work.is_watertight:
        trimesh.repair.fill_holes(work)
    if work.is_watertight and work.volume < 0:
        work.invert()
    trimesh.repair.fix_normals(work)

    # Pre-scale uniformly so adaptive flat-base cut operates at realistic print millimeter scale
    ext0 = np.asarray(work.extents, dtype=np.float64)
    approx_h = float(target_height_mm) if (target_height_mm and float(target_height_mm) > 5.0) else (
        float(target_width_mm) if (target_width_mm and float(target_width_mm) > 5.0) else float(target_size_mm)
    )
    if np.max(ext0) > 1e-6:
        work.apply_scale(min(approx_h / max(float(ext0[2]), 1e-6), 240.0 / float(np.max(ext0))))

    b0 = work.bounds
    cxy = (b0[0][:2] + b0[1][:2]) / 2.0
    work.apply_translation([-cxy[0], -cxy[1], -b0[0][2]])

    # Solid Manifold3D Z=0 flat-base slice BEFORE final exact dimension scaling
    height_pre = float(work.extents[2])
    if base_cut_mm > 0.05 and height_pre > 10.0:
        cut_z = min(height_pre * 0.15, max(float(base_cut_mm), min(2.4, height_pre * 0.022)))
        work = _slice_flat_base_manifold(work, cut_z=cut_z)
        work.apply_translation([0.0, 0.0, -float(work.bounds[0][2])])

    # Apply exact target En (width X) / Boy (height Z) scaling after flat base cut
    extents = np.asarray(work.extents, dtype=np.float64)
    has_w = target_width_mm is not None and float(target_width_mm) > 5.0 and extents[0] > 1e-6
    has_h = target_height_mm is not None and float(target_height_mm) > 5.0 and extents[2] > 1e-6
    if has_w and has_h:
        sx = min(float(target_width_mm), 240.0) / float(extents[0])
        sz = min(float(target_height_mm), 240.0) / float(extents[2])
        sy = min(float(np.sqrt(sx * sz)), 240.0 / max(float(extents[1]), 1e-6))
        work.apply_scale([sx, sy, sz])
    elif has_h:
        scale = float(target_height_mm) / float(extents[2])
        max_after = float(np.max(extents)) * scale
        if max_after > 240.0:
            scale = 240.0 / float(np.max(extents))
        work.apply_scale(scale)
    elif has_w:
        scale = float(target_width_mm) / float(extents[0])
        max_after = float(np.max(extents)) * scale
        if max_after > 240.0:
            scale = 240.0 / float(np.max(extents))
        work.apply_scale(scale)
    else:
        max_dim = float(np.max(extents))
        if max_dim > 1e-6:
            work.apply_scale(float(target_size_mm) / max_dim)

    work = _optimize_mesh_for_slicer(work, max_faces=260_000)

    bounds = work.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    work.apply_translation([-center_xy[0], -center_xy[1], -bounds[0][2]])
    work.update_faces(work.nondegenerate_faces())
    work.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(work)
    if not work.is_watertight:
        trimesh.repair.fill_holes(work)
        trimesh.repair.fix_winding(work)

    return work


def _normalize_engine_id(engine: str) -> str:
    """Map legacy or friendly engine strings to canonical engine keys."""
    if engine in ENGINE_CATALOG:
        return engine
    low = (engine or "").lower()
    if "smart" in low or "akıllı" in low or "akilli" in low or "oto" in low:
        return ENGINE_SMART_AUTO
    if "triposg" in low:
        return ENGINE_TRIPOSG_PRO
    if "2mv" in low or "çoklu" in low or "multiview" in low:
        return ENGINE_HUNYUAN_MV
    if "mini" in low or "turbo" in low:
        return ENGINE_HUNYUAN_MINI
    if "rölyef" in low or "relief" in low or "2.5d" in low:
        return ENGINE_LOCAL_RELIEF
    return ENGINE_HUNYUAN_PRO


def load_history() -> list[dict[str, Any]]:
    """Load persisted project history from output_models/history.json."""
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def append_history(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Prepend a project record to output_models/history.json (max 40 entries)."""
    items = load_history()
    items = [item for item in items if item.get("id") != entry.get("id")]
    items.insert(0, entry)
    items = items[:40]
    HISTORY_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def delete_history_item(item_id: str) -> list[dict[str, Any]]:
    """Remove a history record by id."""
    items = [item for item in load_history() if item.get("id") != item_id]
    HISTORY_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def generate_3d_from_image(
    image_path: str | None = None,
    view_images: dict[str, str] | None = None,
    engine: str = ENGINE_HUNYUAN_PRO,
    comfyui_url: str = "http://127.0.0.1:8188",
    target_size_mm: float = 80.0,
    target_width_mm: float | None = None,
    target_height_mm: float | None = None,
    base_cut_mm: float = 0.8,
    auto_fallback_local: bool = True,
    quality_mode: str = local_hunyuan3d.QUALITY_HIGH,
    steps: int | None = None,
    octree_resolution: int | None = None,
    prompt_tr: str = "",
    multicolor_ams: bool = True,
    max_colors: int = 4,
    use_ai_vision: bool = True,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> MeshGenerationResult:
    """Convert single or multi-view image(s) into Bambu-ready .3mf, .stl, .obj, and .glb."""
    requested_engine_id = _normalize_engine_id(engine)
    valid_views = {k: v for k, v in (view_images or {}).items() if v and Path(v).exists()}
    primary_img = image_path if (image_path and Path(image_path).exists()) else valid_views.get("front")
    if not primary_img and valid_views:
        primary_img = next(iter(valid_views.values()))
    if not primary_img or not Path(primary_img).exists():
        raise FileNotFoundError("Önce geçerli bir fotoğraf yükleyin veya üretin.")

    cutout_path = ""
    plan: vision_director.Vision3DPlan | None = None
    if requested_engine_id in (ENGINE_SMART_AUTO, ENGINE_LOCAL_RELIEF) or multicolor_ams:
        if progress_cb:
            progress_cb("vision", 10, "AI fotoğrafı analiz ediyor ve renk/derinlik planı çıkarıyor...")
        cutout_rgba, cutout_path = multicolor_3d._prepare_clean_cutout_rgba(
            image_path=primary_img,
            cutout_preview_dir=CUTOUTS_DIR,
        )
        plan = vision_director.analyze_image_for_3d(
            primary_img,
            prompt_tr=prompt_tr,
            max_colors=max_colors,
            use_ai_vision=use_ai_vision,
            cutout_rgba=cutout_rgba,
        )

    engine_id = requested_engine_id
    if requested_engine_id == ENGINE_SMART_AUTO:
        if len(valid_views) >= 2:
            engine_id = ENGINE_HUNYUAN_MV
        elif plan is not None and plan.recommended_style == "sculptural_relief":
            engine_id = ENGINE_LOCAL_RELIEF
        elif local_hunyuan3d.is_model_cached(local_hunyuan3d.MODEL_PRO_2_0):
            engine_id = ENGINE_HUNYUAN_PRO
        else:
            engine_id = ENGINE_TRIPOSG_PRO

    spec = ENGINE_CATALOG[engine_id]
    used_engine = spec["name"]
    if requested_engine_id == ENGINE_SMART_AUTO:
        used_engine = f"Akıllı AI · {spec['name']}"

    telemetry: dict[str, Any] = {}
    if plan is not None:
        telemetry["vision_plan"] = plan.to_dict()
        telemetry["ams_palette"] = plan.ams_palette

    rotate_z_up = False
    ref_stem = Path(primary_img).stem
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = f"{ref_stem}_{engine_id}_{timestamp}"
    threemf_path = OUTPUT_MODELS_DIR / f"{base_name}.3mf"
    stl_path = OUTPUT_MODELS_DIR / f"{base_name}.stl"
    obj_path = OUTPUT_MODELS_DIR / f"{base_name}.obj"
    glb_path = OUTPUT_MODELS_DIR / f"{base_name}.glb"

    if engine_id == ENGINE_LOCAL_RELIEF:
        assert plan is not None
        relief_span_mm = max(
            float(target_size_mm),
            float(target_width_mm or 0.0),
            float(target_height_mm or 0.0),
        )
        mc_res = multicolor_3d.build_multicolor_sculptural_relief(
            image_path=primary_img,
            plan=plan,
            target_size_mm=min(240.0, max(20.0, relief_span_mm)),
            cutout_path=cutout_path or None,
            cutout_preview_dir=CUTOUTS_DIR,
            progress_cb=progress_cb,
        )
        parts = mc_res["parts"]
        clean_mesh = mc_res["fused_mesh"]
        glb_scene = mc_res["glb_scene"]
        cutout_path = mc_res.get("cutout_path", "")
        telemetry.update(mc_res.get("telemetry") or {})

        if progress_cb:
            progress_cb("export", 92, "Çok renkli Bambu Studio .3MF ve .STL / .OBJ hazırlanıyor...")

        if multicolor_ams and len(parts) > 1:
            export_3mf.export_bambu_multicolor_3mf(
                parts,
                threemf_path,
                assembly_name=base_name,
                description=plan.thinking_summary_tr,
            )
            all_meshes = [p["mesh"] for p in parts]
            is_wt = all(bool(m.is_watertight) for m in all_meshes)
            total_faces = sum(len(m.faces) for m in all_meshes)
            total_verts = sum(len(m.vertices) for m in all_meshes)
            vol_cm3 = sum(abs(float(m.volume)) / 1000.0 for m in all_meshes if m.is_watertight)
        else:
            export_3mf.export_mesh_to_3mf(clean_mesh, threemf_path, model_name=base_name)
            is_wt = bool(clean_mesh.is_watertight)
            total_faces = int(len(clean_mesh.faces))
            total_verts = int(len(clean_mesh.vertices))
            vol_cm3 = abs(float(clean_mesh.volume)) / 1000.0 if is_wt else 0.0

        clean_mesh.export(stl_path)
        clean_mesh.export(obj_path)
        glb_scene.export(glb_path)
        ext = tuple(round(float(v), 2) for v in clean_mesh.extents)
        min_z = round(float(clean_mesh.bounds[0][2]), 4)
        est_pla_g = round(vol_cm3 * 1.24 * 0.35, 1) if vol_cm3 > 0 else 0.0
    else:
        if engine_id == ENGINE_HUNYUAN_MV:
            if not valid_views:
                valid_views = {"front": primary_img}
            raw_mesh, eng_tel = local_hunyuan3d.generate_hunyuan3d_mesh(
                view_images=valid_views,
                model_key=local_hunyuan3d.MODEL_MV_2_0,
                quality_mode=quality_mode,
                steps=steps,
                octree_resolution=octree_resolution,
                cutout_preview_dir=CUTOUTS_DIR,
                progress_cb=progress_cb,
            )
            rotate_z_up = True
            cutout_path = eng_tel.get("cutout_path", "")
            telemetry.update(eng_tel)
        elif engine_id == ENGINE_TRIPOSG_PRO:
            hier_depth = 9 if quality_mode == local_hunyuan3d.QUALITY_ULTRA else 8
            raw_mesh, eng_tel = local_triposg.generate_triposg_mesh(
                image_path=primary_img,
                steps=steps or 35,
                hierarchical_depth=hier_depth,
                cutout_preview_dir=CUTOUTS_DIR,
                progress_cb=progress_cb,
            )
            rotate_z_up = True
            cutout_path = eng_tel.get("cutout_path", "")
            telemetry.update(eng_tel)
        else:
            model_key = (
                local_hunyuan3d.MODEL_PRO_2_0
                if engine_id == ENGINE_HUNYUAN_PRO
                else local_hunyuan3d.MODEL_MINI_TURBO
            )
            raw_mesh, eng_tel = local_hunyuan3d.generate_hunyuan3d_mesh(
                image_path=primary_img,
                model_key=model_key,
                quality_mode=quality_mode,
                steps=steps,
                octree_resolution=octree_resolution,
                cutout_preview_dir=CUTOUTS_DIR,
                progress_cb=progress_cb,
            )
            rotate_z_up = True
            cutout_path = eng_tel.get("cutout_path", "")
            telemetry.update(eng_tel)

        if _is_collapsed_noise_cube(raw_mesh):
            raise RuntimeError(
                "3D rekonstrüksiyon tutarsız/parazitli bir küp alanına çöktü. "
                "Çoklu Açı yalnızca aynı tek nesnenin 90° döndürülmüş tutarlı açılarıyla çalışır "
                "(kesilmiş iç + bütün dış gibi farklı fotoğrafları karıştırmayın). "
                "En temiz sonuç için tek net bir fotoğraf yükleyip Hunyuan3D-2.0 Pro veya TripoSG 1.5B motorunu kullanın."
            )

        if progress_cb:
            progress_cb("export", 80, "Z=0 düz taban kesimi ve FDM yüzey optimizasyonu yapılıyor...")

        clean_mesh = postprocess_mesh_for_fdm(
            raw_mesh,
            target_size_mm=target_size_mm,
            target_width_mm=target_width_mm,
            target_height_mm=target_height_mm,
            base_cut_mm=base_cut_mm,
            rotate_y_up_to_z_up=rotate_z_up,
        )

        if multicolor_ams and plan is not None:
            mc_res = multicolor_3d.colorize_and_sculpt_3d_mesh(
                clean_mesh,
                image_path=primary_img,
                cutout_path=cutout_path,
                plan=plan,
                progress_cb=progress_cb,
            )
            parts = mc_res["parts"]
            clean_mesh = mc_res["fused_mesh"]
            glb_scene = mc_res["glb_scene"]
            if not cutout_path:
                cutout_path = mc_res.get("cutout_path", "")
            telemetry.update(mc_res.get("telemetry") or {})

            if progress_cb:
                progress_cb("export", 94, "Çok renkli Bambu Studio .3MF ve .STL / .OBJ hazırlanıyor...")

            if len(parts) > 1:
                export_3mf.export_bambu_multicolor_3mf(
                    parts,
                    threemf_path,
                    assembly_name=base_name,
                    description=plan.thinking_summary_tr,
                )
                all_meshes = [p["mesh"] for p in parts]
                is_wt = all(bool(m.is_watertight) for m in all_meshes)
                total_faces = sum(len(m.faces) for m in all_meshes)
                total_verts = sum(len(m.vertices) for m in all_meshes)
                vol_cm3 = sum(abs(float(m.volume)) / 1000.0 for m in all_meshes if m.is_watertight)
            else:
                export_3mf.export_mesh_to_3mf(clean_mesh, threemf_path, model_name=base_name)
                is_wt = bool(clean_mesh.is_watertight)
                total_faces = int(len(clean_mesh.faces))
                total_verts = int(len(clean_mesh.vertices))
                vol_cm3 = abs(float(clean_mesh.volume)) / 1000.0 if is_wt else 0.0

            clean_mesh.export(stl_path)
            clean_mesh.export(obj_path)
            glb_scene.export(glb_path)
        else:
            if progress_cb:
                progress_cb("export", 92, "Z=0 düz taban kesimi ve .3MF / .STL / .OBJ çıktıları hazırlanıyor...")
            export_3mf.export_mesh_to_3mf(clean_mesh, threemf_path, model_name=base_name)
            clean_mesh.export(stl_path)
            clean_mesh.export(obj_path)
            clean_mesh.export(glb_path)
            is_wt = bool(clean_mesh.is_watertight)
            total_faces = int(len(clean_mesh.faces))
            total_verts = int(len(clean_mesh.vertices))
            vol_cm3 = abs(float(clean_mesh.volume)) / 1000.0 if is_wt else 0.0

        ext = tuple(round(float(v), 2) for v in clean_mesh.extents)
        min_z = round(float(clean_mesh.bounds[0][2]), 4)
        est_pla_g = round(vol_cm3 * 1.24 * 0.35, 1) if vol_cm3 > 0 else 0.0

    telemetry_line = ""
    if telemetry:
        telemetry_line = (
            f"⚡ Süre: `{telemetry.get('elapsed_sec', 0)} sn` | "
            f"Cihaz: `{telemetry.get('device_name', 'GPU')}` | "
            f"Pik VRAM: `{telemetry.get('peak_vram_gb', 0)} GB`"
        )

    if telemetry.get("auto_rescued_view"):
        used_engine = "Hunyuan3D-2MV (Otomatik En Net Açı Kurtarma)"

    status_lines = [f"✅ **3D Model Hazır** (`{used_engine}`)"]
    if telemetry.get("auto_rescued_view"):
        status_lines.append(
            f"🛡️ **Çelişen Açı Koruması:** Yüklenen çoklu açılar birbiriyle çeliştiği için otomatik olarak en net açı (`{telemetry['auto_rescued_view']}`) seçildi."
        )
    if telemetry_line:
        status_lines.append(telemetry_line)

    stats_md = (
        f"- **Boyutlar (X × Y × Z):** `{ext[0]} × {ext[1]} × {ext[2]} mm`\n"
        f"- **Taban Hizası (Z min):** `{min_z} mm` (Z=0 kesimi: `{base_cut_mm} mm`)\n"
        f"- **Topoloji:** `{'Watertight / Manifold' if is_wt else 'Onarılmış Yüzey'}`\n"
        f"- **Üçgen / Köşe:** `{total_faces:,} / {total_verts:,}`\n"
        f"- **Tahmini PLA:** `~{est_pla_g} g`"
    )

    if progress_cb:
        progress_cb("done", 100, "3D model (.3MF / .STL / .OBJ) hazır!")

    return MeshGenerationResult(
        threemf_path=str(threemf_path),
        stl_path=str(stl_path),
        obj_path=str(obj_path),
        glb_path=str(glb_path),
        cutout_path=cutout_path,
        engine_id=engine_id,
        engine_used=used_engine,
        status_message="\n\n".join(status_lines),
        stats_markdown=stats_md,
        is_watertight=is_wt,
        vertex_count=total_verts,
        face_count=total_faces,
        dimensions_mm=ext,
        pla_grams=est_pla_g,
        telemetry=telemetry,
    )


def generate_customized_template(
    template_path: str | Path,
    design_image_path: str | Path | None = None,
    design_mesh_path: str | Path | None = None,
    apply_mode: str = "inlay",
    surface_side: str = "auto",
    fit_mode: str = "smart_center",
    extract_mode: str = "auto",
    design_scale_pct: float = 68.0,
    depth_mm: float = 0.8,
    offset_x_mm: float = 0.0,
    offset_y_mm: float = 0.0,
    rotation_deg: float = 0.0,
    invert: bool = False,
    multipart_3mf: bool = True,
    sculpture_engine: str = ENGINE_HUNYUAN_PRO,
    quality_mode: str = local_hunyuan3d.QUALITY_HIGH,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> MeshGenerationResult:
    """Apply a design image or 3D mesh onto a 1:1 mm mold/template and export Bambu-ready outputs."""
    res = template_customizer.apply_design_to_template(
        template_path=template_path,
        design_image_path=design_image_path,
        design_mesh_path=design_mesh_path,
        apply_mode=apply_mode,
        surface_side=surface_side,
        fit_mode=fit_mode,
        extract_mode=extract_mode,
        design_scale_pct=design_scale_pct,
        depth_mm=depth_mm,
        offset_x_mm=offset_x_mm,
        offset_y_mm=offset_y_mm,
        rotation_deg=rotation_deg,
        invert=invert,
        multipart_3mf=multipart_3mf,
        sculpture_engine=_normalize_engine_id(sculpture_engine),
        quality_mode=quality_mode,
        progress_cb=progress_cb,
    )

    if progress_cb:
        progress_cb("export", 92, "Çok parçalı .3MF (Bambu Studio) ve .STL / .OBJ hazırlanıyor...")

    parts = res["parts"]
    fused_mesh: trimesh.Trimesh = res["fused_mesh"]
    glb_scene: trimesh.Scene = res["glb_scene"]

    ref_stem = Path(template_path).stem
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = f"{ref_stem}_{apply_mode}_{timestamp}"

    threemf_path = OUTPUT_MODELS_DIR / f"{base_name}.3mf"
    stl_path = OUTPUT_MODELS_DIR / f"{base_name}.stl"
    obj_path = OUTPUT_MODELS_DIR / f"{base_name}.obj"
    glb_path = OUTPUT_MODELS_DIR / f"{base_name}.glb"

    if len(parts) > 1 and multipart_3mf:
        export_3mf.export_multipart_to_3mf(
            parts, threemf_path, assembly_name=base_name
        )
    else:
        export_3mf.export_mesh_to_3mf(
            fused_mesh, threemf_path, model_name=base_name
        )

    fused_mesh.export(stl_path)
    fused_mesh.export(obj_path)
    glb_scene.export(glb_path)

    all_meshes = [p["mesh"] for p in parts]
    combined = (
        all_meshes[0] if len(all_meshes) == 1 else trimesh.util.concatenate(all_meshes)
    )
    ext = tuple(round(float(v), 2) for v in combined.extents)
    min_z = round(float(combined.bounds[0][2]), 4)
    is_wt = all(bool(m.is_watertight) for m in all_meshes)
    vol_cm3 = sum(
        abs(float(m.volume)) / 1000.0 for m in all_meshes if m.is_watertight
    )
    est_pla_g = round(vol_cm3 * 1.24 * 0.35, 1) if vol_cm3 > 0 else 0.0

    mode_labels = {
        "inlay": "Renkli Gömme (AMS)",
        "emboss": "2.5D Kabartma",
        "engrave": "İçe Oyma",
        "sculpture_3d": "3D AI Heykel + Kalıp",
    }
    mode_tr = mode_labels.get(apply_mode, apply_mode)
    used_engine = f"3D Kalıp + {mode_tr}"

    telemetry = dict(res.get("telemetry") or {})
    telemetry["template_dims_mm"] = list(res.get("template_dims_mm") or ext)
    telemetry["used_side_label"] = res.get("used_side_label", "")
    telemetry["part_count"] = len(parts)

    stats_md = (
        f"- **Kalıp + Çıktı (X × Y × Z):** `{ext[0]} × {ext[1]} × {ext[2]} mm`\n"
        f"- **İşlenen Yüzey:** `{res.get('used_side_label', '')}` | **Parça Sayısı:** `{len(parts)}`\n"
        f"- **Taban Hizası (Z min):** `{min_z} mm`\n"
        f"- **Topoloji:** `{'Watertight / Manifold' if is_wt else 'Onarılmış Yüzey'}`\n"
        f"- **Üçgen / Köşe:** `{len(combined.faces):,} / {len(combined.vertices):,}`\n"
        f"- **Tahmini PLA:** `~{est_pla_g} g`"
    )

    if progress_cb:
        progress_cb("done", 100, "Kalıp + Tasarım (.3MF / .STL / .OBJ) hazır!")

    return MeshGenerationResult(
        threemf_path=str(threemf_path),
        stl_path=str(stl_path),
        obj_path=str(obj_path),
        glb_path=str(glb_path),
        cutout_path=str(res.get("cutout_path") or ""),
        engine_id=ENGINE_TEMPLATE_CUSTOMIZER,
        engine_used=used_engine,
        status_message=f"✅ **{used_engine} Hazır**\n\n⚡ Süre: `{telemetry.get('elapsed_sec', 0)} sn`",
        stats_markdown=stats_md,
        is_watertight=is_wt,
        vertex_count=int(len(combined.vertices)),
        face_count=int(len(combined.faces)),
        dimensions_mm=ext,
        pla_grams=est_pla_g,
        telemetry=telemetry,
    )
