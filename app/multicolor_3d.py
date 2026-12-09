"""Multi-Color Sculptural 2.5D Relief & Volumetric 3D Color/Relief Sculpting Engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import manifold3d as m3d
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from app import local_hunyuan3d, vision_director


@dataclass
class CameraMatch:
    """Best orthographic camera pose aligning a 3D mesh silhouette to a cutout image."""

    rot_3x3: np.ndarray
    scale: float
    offset_u: float
    offset_v: float
    flip_x: bool
    iou: float
    img_w: int
    img_h: int


def _trimesh_to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    """Convert a watertight Trimesh to a Manifold3D solid."""
    m_in = m3d.Mesh(
        vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
    )
    return m3d.Manifold(m_in)


def _manifold_to_trimesh(man: m3d.Manifold) -> trimesh.Trimesh:
    """Convert a Manifold3D solid back into a clean Trimesh without collapsing sliver edges."""
    raw = man.to_mesh()
    verts = np.asarray(raw.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(raw.tri_verts, dtype=np.int64)
    if len(verts) < 4 or len(faces) < 4:
        return trimesh.Trimesh()
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if not out.is_watertight:
        out = _repair_watertight(out)
    else:
        trimesh.repair.fix_normals(out)
    return out


def _repair_watertight(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Ensure a mesh is clean and watertight with outward winding."""
    work = mesh.copy()
    work.merge_vertices()
    work.update_faces(work.nondegenerate_faces())
    work.update_faces(work.unique_faces())
    work.remove_unreferenced_vertices()
    if not work.is_watertight:
        trimesh.repair.fill_holes(work)
    trimesh.repair.fix_winding(work)
    if work.is_watertight and work.volume < 0:
        work.invert()
    trimesh.repair.fix_normals(work)
    return work


def _apply_pbr_color(mesh: trimesh.Trimesh, color_hex: str) -> trimesh.Trimesh:
    """Attach a matte PLA PBRMaterial to a Trimesh so GLB viewers show exact filament colors."""
    out = mesh.copy()
    rgb = vision_director._hex_to_rgb(color_hex)
    rgba = [int(rgb[0]), int(rgb[1]), int(rgb[2]), 255]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=rgba,
        roughnessFactor=0.58,
        metallicFactor=0.04,
    )
    out.visual = trimesh.visual.TextureVisuals(material=mat)
    return out


def _build_colored_glb_scene(parts: list[dict[str, Any]]) -> trimesh.Scene:
    """Assemble colored Trimesh parts into a single multi-node GLB-ready Scene."""
    scene = trimesh.Scene()
    for idx, p in enumerate(parts):
        colored = _apply_pbr_color(p["mesh"], str(p.get("color_hex") or "#E8C088"))
        node_name = str(p.get("name") or f"AMS_{idx + 1}")
        scene.add_geometry(colored, node_name=node_name, geom_name=node_name)
    return scene


def _prepare_clean_cutout_rgba(
    image_path: str | Path,
    cutout_path: str | Path | None = None,
    cutout_preview_dir: Path | None = None,
    target_size: int = 512,
) -> tuple[Image.Image, str]:
    """Load an existing cutout or segment foreground cleanly with rembg + corner fallback."""
    if cutout_path and Path(cutout_path).exists():
        with Image.open(cutout_path) as im:
            rgba = im.convert("RGBA")
        return rgba, str(cutout_path)

    preview_path: Path | None = None
    if cutout_preview_dir is not None:
        cutout_preview_dir.mkdir(parents=True, exist_ok=True)
        preview_path = cutout_preview_dir / f"cutout_mc_{int(time.time())}.png"

    try:
        rgba = local_hunyuan3d.prepare_rgba_input(
            image_path=str(image_path),
            save_preview_path=preview_path,
        )
        return rgba, str(preview_path) if preview_path else ""
    except Exception:
        with Image.open(image_path) as im:
            rgba = local_hunyuan3d._fallback_corner_cutout(im)
        if preview_path is not None:
            rgba.save(preview_path, format="PNG")
            return rgba, str(preview_path)
        return rgba, ""


def _fix_binary_diagonal_pinches(mask: np.ndarray) -> np.ndarray:
    """Break 2x2 diagonal checkerboard pinches so grid boundaries remain 2-manifold."""
    out = mask.copy()
    for _ in range(12):
        diag_a = out[:-1, :-1] & out[1:, 1:] & (~out[:-1, 1:]) & (~out[1:, :-1])
        diag_b = (~out[:-1, :-1]) & (~out[1:, 1:]) & out[:-1, 1:] & out[1:, :-1]
        if not np.any(diag_a) and not np.any(diag_b):
            break
        if np.any(diag_a):
            ys, xs = np.where(diag_a)
            out[ys, xs + 1] = True
        if np.any(diag_b):
            ys, xs = np.where(diag_b)
            out[ys, xs] = True
    return out


def _fix_partition_diagonal_pinches(
    label_map: np.ndarray,
    fg_mask: np.ndarray,
    num_colors: int,
) -> np.ndarray:
    """Break 2x2 diagonal pinches on every color partition inside fg_mask without losing disjointness."""
    out = label_map.copy()
    for _ in range(6):
        any_changed = False
        for k in range(num_colors):
            mk = fg_mask & (out == k)
            diag_a = mk[:-1, :-1] & mk[1:, 1:] & (~mk[:-1, 1:]) & (~mk[1:, :-1])
            diag_b = (~mk[:-1, :-1]) & (~mk[1:, 1:]) & mk[:-1, 1:] & mk[1:, :-1]
            if np.any(diag_a):
                ys, xs = np.where(diag_a)
                for y, x in zip(ys, xs):
                    if fg_mask[y, x + 1]:
                        out[y, x + 1] = k
                        any_changed = True
                    elif fg_mask[y + 1, x]:
                        out[y + 1, x] = k
                        any_changed = True
            if np.any(diag_b):
                ys, xs = np.where(diag_b)
                for y, x in zip(ys, xs):
                    if fg_mask[y, x]:
                        out[y, x] = k
                        any_changed = True
                    elif fg_mask[y + 1, x + 1]:
                        out[y + 1, x + 1] = k
                        any_changed = True
        if not any_changed:
            break
    return out


def segment_image_to_ams_labels(
    rgba: Image.Image,
    plan: vision_director.Vision3DPlan,
    max_grid: int = 280,
) -> dict[str, Any]:
    """Crop cutout RGBA, bilateral-smooth, and quantize foreground pixels to AMS palette labels."""
    arr_full = np.asarray(rgba.convert("RGBA"))
    alpha_full = arr_full[..., 3]
    fg_full = alpha_full > 128
    if int(fg_full.sum()) < 32:
        fg_full = np.ones(alpha_full.shape, dtype=bool)

    ys, xs = np.where(fg_full)
    h0, w0 = alpha_full.shape
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(h0, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(w0, int(xs.max()) + 3)

    crop_rgba = Image.fromarray(arr_full[y0:y1, x0:x1], mode="RGBA")
    cw, ch = crop_rgba.size
    scale = float(max_grid) / float(max(cw, ch, 1))
    gw = max(32, int(round(cw * scale)))
    gh = max(32, int(round(ch * scale)))

    resized = crop_rgba.resize((gw, gh), Image.Resampling.LANCZOS)
    res_arr = np.asarray(resized)
    rgb = res_arr[..., :3]
    fg_mask = res_arr[..., 3] > 205
    if int(fg_mask.sum()) < 256:
        fg_mask = res_arr[..., 3] > 120
    fg_mask = ndimage.binary_closing(fg_mask, iterations=1)
    fg_mask = ndimage.binary_fill_holes(fg_mask)
    # Strip soft neutral-gray outer drop-shadow halo when object is chromatic
    if int(fg_mask.sum()) >= 64:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if float((hsv[..., 1][fg_mask] >= 45).mean()) > 0.30:
            chroma_core = fg_mask & (~((hsv[..., 1] < 28) & (hsv[..., 2] > 140)))
            filled_core = ndimage.binary_fill_holes(chroma_core)
            if int(filled_core.sum()) >= int(fg_mask.sum() * 0.55):
                fg_mask = filled_core
    fg_mask[0, :] = False
    fg_mask[-1, :] = False
    fg_mask[:, 0] = False
    fg_mask[:, -1] = False

    # Keep main connected component(s) >= 2% of largest
    labeled_fg, n_fg = ndimage.label(fg_mask)
    if n_fg > 1:
        sizes = ndimage.sum(fg_mask, labeled_fg, range(1, n_fg + 1))
        max_sz = float(np.max(sizes))
        keep = np.zeros_like(fg_mask)
        for lbl in range(1, n_fg + 1):
            if float(sizes[lbl - 1]) >= max_sz * 0.02:
                keep |= labeled_fg == lbl
        fg_mask = keep

    fg_mask = _fix_binary_diagonal_pinches(fg_mask)

    # Bilateral filter keeps sharp edges between color regions while removing camera/JPEG noise
    rgb_smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=28, sigmaSpace=28)

    palette = plan.ams_palette
    k = len(palette)
    pal_rgb = np.vstack([vision_director._hex_to_rgb(p["hex"]) for p in palette])
    pal_lab = vision_director._rgb_to_lab(pal_rgb)  # (K, 3)

    img_lab = cv2.cvtColor(rgb_smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    weights = np.array([0.70, 1.45, 1.45], dtype=np.float32)

    fg_lab = img_lab[fg_mask]
    dists = np.linalg.norm((fg_lab[:, None, :] - pal_lab[None, :, :]) * weights, axis=-1)
    fg_labels = np.argmin(dists, axis=1).astype(np.int32)

    label_map = np.full((gh, gw), -1, dtype=np.int32)
    label_map[fg_mask] = fg_labels

    # Remove tiny isolated color noise specks (< min_speck pixels) via nearest valid neighbor fill
    min_speck = max(6, int(round(8 * ((max_grid / 280.0) ** 2))))
    clean_keep = np.zeros_like(fg_mask)
    for idx in range(k):
        mk = label_map == idx
        if not np.any(mk):
            continue
        comp, n_comp = ndimage.label(mk)
        sizes = ndimage.sum(mk, comp, range(1, n_comp + 1))
        for c_id in range(1, n_comp + 1):
            if float(sizes[c_id - 1]) >= min_speck:
                clean_keep |= comp == c_id

    if np.any(clean_keep) and np.any(fg_mask & (~clean_keep)):
        _, nearest_idx = ndimage.distance_transform_edt(~clean_keep, return_indices=True)
        hole_mask = fg_mask & (~clean_keep)
        label_map[hole_mask] = label_map[nearest_idx[0][hole_mask], nearest_idx[1][hole_mask]]

    label_map = _fix_partition_diagonal_pinches(label_map, fg_mask, k)

    return {
        "rgb": rgb,
        "rgb_smooth": rgb_smooth,
        "fg_mask": fg_mask,
        "label_map": label_map,
        "crop_box": (x0, y0, x1, y1),
        "crop_size": (gw, gh),
    }


def _build_watertight_grid_slab(
    cell_mask: np.ndarray,
    z_top_grid: np.ndarray,
    z_bot_scalar: float,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
) -> trimesh.Trimesh:
    """Build a strictly watertight solid mesh for a pixel-grid mask between z_bot_scalar and z_top_grid."""
    if not np.any(cell_mask):
        return trimesh.Trimesh()

    work_mask = _fix_binary_diagonal_pinches(cell_mask)
    rows, cols = work_mask.shape
    n_grid = (rows + 1) * (cols + 1)

    top_verts = np.column_stack([x_coords.ravel(), y_coords.ravel(), z_top_grid.ravel()])
    bot_verts = np.column_stack(
        [x_coords.ravel(), y_coords.ravel(), np.full(n_grid, float(z_bot_scalar), dtype=np.float64)]
    )
    vertices = np.vstack([top_verts, bot_verts])

    def tid(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return r * (cols + 1) + c

    def bid(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        return n_grid + r * (cols + 1) + c

    ar, ac = np.where(work_mask)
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

    n_mask = work_mask & (~np.pad(work_mask[:-1, :], ((1, 0), (0, 0)), constant_values=False))
    nr, nc = np.where(n_mask)
    if len(nr):
        faces.append(np.column_stack([tid(nr, nc), tid(nr, nc + 1), bid(nr, nc + 1)]))
        faces.append(np.column_stack([tid(nr, nc), bid(nr, nc + 1), bid(nr, nc)]))

    s_mask = work_mask & (~np.pad(work_mask[1:, :], ((0, 1), (0, 0)), constant_values=False))
    sr, sc = np.where(s_mask)
    if len(sr):
        faces.append(np.column_stack([tid(sr + 1, sc), bid(sr + 1, sc + 1), tid(sr + 1, sc + 1)]))
        faces.append(np.column_stack([tid(sr + 1, sc), bid(sr + 1, sc), bid(sr + 1, sc + 1)]))

    w_mask = work_mask & (~np.pad(work_mask[:, :-1], ((0, 0), (1, 0)), constant_values=False))
    wr, wc = np.where(w_mask)
    if len(wr):
        faces.append(np.column_stack([tid(wr, wc), bid(wr + 1, wc), tid(wr + 1, wc)]))
        faces.append(np.column_stack([tid(wr, wc), bid(wr, wc), bid(wr + 1, wc)]))

    e_mask = work_mask & (~np.pad(work_mask[:, 1:], ((0, 0), (0, 1)), constant_values=False))
    er, ec = np.where(e_mask)
    if len(er):
        faces.append(np.column_stack([tid(er, ec + 1), tid(er + 1, ec + 1), bid(er + 1, ec + 1)]))
        faces.append(np.column_stack([tid(er, ec + 1), bid(er + 1, ec + 1), bid(er, ec + 1)]))

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=True)
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight:
        mesh = _repair_watertight(mesh)
    return mesh


def _pixel_heights_to_corner_grid(pixel_height: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average cell heights onto (rows+1, cols+1) corner vertices over active cells."""
    pad_h = np.pad(np.where(mask, pixel_height, 0.0), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    pad_m = np.pad(mask.astype(np.float32), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    corner_sum = pad_h[:-1, :-1] + pad_h[:-1, 1:] + pad_h[1:, :-1] + pad_h[1:, 1:]
    corner_cnt = pad_m[:-1, :-1] + pad_m[:-1, 1:] + pad_m[1:, :-1] + pad_m[1:, 1:]
    return np.divide(
        corner_sum,
        np.maximum(corner_cnt, 1.0),
        out=np.zeros_like(corner_sum),
        where=corner_cnt > 0,
    )


def build_multicolor_sculptural_relief(
    image_path: str | Path,
    plan: vision_director.Vision3DPlan,
    target_size_mm: float = 80.0,
    relief_depth_mm: float = 8.0,
    base_thickness_mm: float = 2.4,
    max_grid: int = 280,
    cutout_path: str | Path | None = None,
    cutout_preview_dir: Path | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Build a high-resolution watertight multi-color Bambu AMS sculptural 2.5D relief."""
    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("cutout", 25, "Görsel silueti ve renk bölgeleri ayrıştırılıyor...")

    rgba, resolved_cutout = _prepare_clean_cutout_rgba(
        image_path=image_path,
        cutout_path=cutout_path,
        cutout_preview_dir=cutout_preview_dir,
        target_size=512,
    )
    cutout_path = resolved_cutout
    seg = segment_image_to_ams_labels(rgba, plan=plan, max_grid=max_grid)
    rgb = seg["rgb"]
    fg_mask = seg["fg_mask"]
    label_map = seg["label_map"]
    rows, cols = fg_mask.shape

    if progress_cb:
        progress_cb("sculpt", 52, "Çok katmanlı kabartma yüksekliği ve detay oyukları hesaplanıyor...")

    z_base = min(float(base_thickness_mm), float(relief_depth_mm) * 0.42)
    relief_span = max(1.2, float(relief_depth_mm) - z_base)
    strength = float(np.clip(plan.surface_detail_strength, 0.2, 1.0))

    # 1. Macro organic curvature from distance transform
    dist_inside = ndimage.distance_transform_edt(fg_mask).astype(np.float32)
    norm_dist = np.clip(dist_inside / max(float(dist_inside.max()), 1.0), 0.0, 1.0)
    macro_dome = 0.30 * relief_span * (norm_dist ** 0.42)

    # 2. Semantic zone offset from Vision3DPlan
    palette = plan.ams_palette
    zone_offsets = np.array([float(p.get("relief_offset_mm", 0.0)) for p in palette], dtype=np.float32)
    semantic_map = np.where(fg_mask, zone_offsets[np.clip(label_map, 0, len(palette) - 1)], 0.0)
    semantic_map = ndimage.gaussian_filter(semantic_map, sigma=1.1) * strength

    # 3. Multi-scale CLAHE shading + crisp seam grooves between filament colors
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    luma_clahe = clahe.apply(gray_u8).astype(np.float32) / 255.0
    luma_smooth = ndimage.gaussian_filter(luma_clahe, sigma=0.7)
    luma_local_mean = ndimage.gaussian_filter(luma_smooth, sigma=7.0)
    micro_detail = (luma_smooth - luma_local_mean) * (0.55 * relief_span * strength)
    macro_tone = luma_smooth * (0.22 * relief_span)

    # Subtle seam groove at color transitions so Bambu Studio borders look sharp
    lbl_diff_x = np.abs(np.diff(label_map, axis=1, prepend=label_map[:, :1])) > 0
    lbl_diff_y = np.abs(np.diff(label_map, axis=0, prepend=label_map[:1, :])) > 0
    seam_edge = (lbl_diff_x | lbl_diff_y) & fg_mask
    seam_groove = ndimage.gaussian_filter(seam_edge.astype(np.float32), sigma=0.6) * 0.28

    pixel_height = z_base + 0.35 * relief_span + macro_dome + macro_tone + micro_detail + semantic_map - seam_groove
    pixel_height = ndimage.gaussian_filter(pixel_height, sigma=0.55)
    pixel_height = np.where(
        fg_mask,
        np.clip(pixel_height, z_base + 0.45, z_base + relief_span * 1.25),
        0.0,
    ).astype(np.float32)

    span_px = float(max(rows, cols))
    step_mm = float(target_size_mm) / max(span_px, 1.0)
    vy, vx = np.mgrid[0 : rows + 1, 0 : cols + 1]
    x_coords = (vx.astype(np.float64) - cols / 2.0) * step_mm
    y_coords = ((rows - vy).astype(np.float64) - rows / 2.0) * step_mm

    if progress_cb:
        progress_cb("mesh", 75, "Her renk için ayrı su sızdırmaz Bambu AMS katı gövdesi örülüyor...")

    parts: list[dict[str, Any]] = []

    # Base slab (0 .. z_base) + Slot 0 sculpted zone unified into a single watertight AMS 1 body
    z_base_grid = np.full((rows + 1, cols + 1), z_base, dtype=np.float64)
    base_slab = _build_watertight_grid_slab(fg_mask, z_base_grid, 0.0, x_coords, y_coords)

    mask_0 = fg_mask & (label_map == 0)
    if np.any(mask_0):
        z_top_0 = _pixel_heights_to_corner_grid(pixel_height, mask_0)
        relief_0 = _build_watertight_grid_slab(mask_0, z_top_0, max(0.2, z_base - 0.08), x_coords, y_coords)
        try:
            man_union = _trimesh_to_manifold(base_slab) + _trimesh_to_manifold(relief_0)
            ams1_mesh = _manifold_to_trimesh(man_union)
            if len(ams1_mesh.faces) < 12 or not ams1_mesh.is_watertight:
                ams1_mesh = base_slab
        except Exception:
            ams1_mesh = base_slab
    else:
        ams1_mesh = base_slab

    ams1_mesh = _repair_watertight(ams1_mesh)
    parts.append(
        {
            "name": f"AMS 1 - {palette[0]['name_tr']}",
            "mesh": ams1_mesh,
            "color_hex": palette[0]["hex"],
            "extruder": 1,
        }
    )

    for k in range(1, len(palette)):
        mk = fg_mask & (label_map == k)
        if int(mk.sum()) < 4:
            continue
        z_top_k = _pixel_heights_to_corner_grid(pixel_height, mk)
        mesh_k = _build_watertight_grid_slab(mk, z_top_k, z_base, x_coords, y_coords)
        if len(mesh_k.faces) < 12:
            continue
        mesh_k = _repair_watertight(mesh_k)
        parts.append(
            {
                "name": f"AMS {k + 1} - {palette[k]['name_tr']}",
                "mesh": mesh_k,
                "color_hex": palette[k]["hex"],
                "extruder": k + 1,
            }
        )

    z_top_all = _pixel_heights_to_corner_grid(pixel_height, fg_mask)
    fused_mesh = _build_watertight_grid_slab(fg_mask, z_top_all, 0.0, x_coords, y_coords)
    fused_mesh = _repair_watertight(fused_mesh)
    glb_scene = _build_colored_glb_scene(parts)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "parts": parts,
        "fused_mesh": fused_mesh,
        "glb_scene": glb_scene,
        "cutout_path": cutout_path,
        "telemetry": {
            "elapsed_sec": elapsed,
            "peak_vram_gb": 0.0,
            "device_name": "CPU + Manifold3D (Multi-Color Relief)",
            "part_count": len(parts),
            "grid_size": [cols, rows],
        },
    }


def _rotation_matrix_az_el_roll(azim_deg: float, elev_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Build upright right-handed 3x3 world->camera rotation matrix (X_right, Y_up, Z_toward_cam)."""
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    rl = np.deg2rad(roll_deg)

    cz, sz = np.cos(az), np.sin(az)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Upright elevation basis: world +Z maps to +Y_cam*cos(el) (top of image),
    # and front (-Y_world at az=0) maps to +Z_cam*cos(el) (closest to camera).
    se, ce = np.sin(el), np.cos(el)
    rx_up = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, se, ce],
            [0.0, -ce, se],
        ],
        dtype=np.float64,
    )

    cr, sr = np.cos(rl), np.sin(rl)
    rr = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    return rr @ rx_up @ rz


def _silhouette_iou(
    pts_centred: np.ndarray,
    rot_3x3: np.ndarray,
    target_mask: np.ndarray,
    flip_x: bool,
    grid_n: int = 96,
) -> tuple[float, float, float, float]:
    """Rasterize rotated 3D points into 96x96 solid silhouette and compute IoU against target_mask."""
    proj = pts_centred @ rot_3x3[:2, :].T
    if flip_x:
        proj[:, 0] = -proj[:, 0]

    u_min, v_min = proj.min(axis=0)
    u_max, v_max = proj.max(axis=0)
    span_u = max(float(u_max - u_min), 1e-6)
    span_v = max(float(v_max - v_min), 1e-6)

    tys, txs = np.where(target_mask)
    tu0, tu1 = float(txs.min()), float(txs.max()) + 1.0
    tv0, tv1 = float(tys.min()), float(tys.max()) + 1.0
    t_w = max(tu1 - tu0, 1.0)
    t_h = max(tv1 - tv0, 1.0)

    # Fit mesh projection inside target bounding box with uniform isotropic scale
    scale = min(t_w / span_u, t_h / span_v)
    t_cu = (tu0 + tu1) * 0.5
    t_cv = (tv0 + tv1) * 0.5
    m_cu = (u_min + u_max) * 0.5
    m_cv = (v_min + v_max) * 0.5

    # Note: image row (v) goes downward while camera +Y goes upward
    px = np.round((proj[:, 0] - m_cu) * scale + t_cu).astype(np.int32)
    py = np.round(-(proj[:, 1] - m_cv) * scale + t_cv).astype(np.int32)
    valid = (px >= 0) & (px < grid_n) & (py >= 0) & (py < grid_n)

    sil = np.zeros((grid_n, grid_n), dtype=np.uint8)
    sil[py[valid], px[valid]] = 1
    kernel = np.ones((3, 3), dtype=np.uint8)
    sil = cv2.dilate(sil, kernel, iterations=1)
    sil_b = ndimage.binary_fill_holes(sil > 0)

    inter = float(np.logical_and(sil_b, target_mask).sum())
    union = float(np.logical_or(sil_b, target_mask).sum())
    iou = inter / max(union, 1.0)
    return iou, scale, t_cu - m_cu * scale, t_cv + m_cv * scale


def align_mesh_to_cutout_camera(
    mesh: trimesh.Trimesh,
    fg_mask: np.ndarray,
) -> CameraMatch:
    """Find the orthographic camera pose whose mesh silhouette best matches the photo cutout."""
    gh, gw = fg_mask.shape
    grid_n = 96
    scale_m = float(grid_n - 8) / float(max(gw, gh, 1))
    rw = max(8, int(round(gw * scale_m)))
    rh = max(8, int(round(gh * scale_m)))
    resized_m = cv2.resize(fg_mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    mask_96 = np.zeros((grid_n, grid_n), dtype=bool)
    y_off = (grid_n - rh) // 2
    x_off = (grid_n - rw) // 2
    mask_96[y_off : y_off + rh, x_off : x_off + rw] = resized_m

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    center = verts.mean(axis=0)
    centered = verts - center
    if len(centered) > 7000:
        idx = np.linspace(0, len(centered) - 1, 7000, dtype=np.int64)
        sample = centered[idx]
    else:
        sample = centered

    # Coarse search over upright above-table elevations (0..84 deg) and azimuth
    candidates: list[tuple[float, float, float, float, bool]] = []
    for flip_x in (False, True):
        for az in range(0, 360, 15):
            for el in range(0, 86, 8):
                rot = _rotation_matrix_az_el_roll(float(az), float(el), 0.0)
                iou, _, _, _ = _silhouette_iou(sample, rot, mask_96, flip_x=flip_x, grid_n=grid_n)
                tie_score = iou + (0.005 if not flip_x else 0.0) + (0.003 if 10 <= el <= 55 else 0.0)
                candidates.append((tie_score, iou, float(az), float(el), flip_x))

    candidates.sort(key=lambda x: -x[0])
    top_seeds = candidates[:5]

    best_score = -1.0
    best_iou = -1.0
    best_params = (0.0, 30.0, 0.0, False)
    for _, _, az0, el0, fx in top_seeds:
        for daz in (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0):
            for del_ in (-8.0, -4.0, 0.0, 4.0, 8.0):
                for rl in (-8.0, -4.0, 0.0, 4.0, 8.0):
                    az = az0 + daz
                    el = float(np.clip(el0 + del_, 0.0, 89.5))
                    rot = _rotation_matrix_az_el_roll(az, el, rl)
                    iou, _, _, _ = _silhouette_iou(sample, rot, mask_96, flip_x=fx, grid_n=grid_n)
                    score = iou + (0.005 if not fx else 0.0) + (0.003 if 10.0 <= el <= 55.0 else 0.0) - (0.001 if abs(rl) > 0.1 else 0.0)
                    if score > best_score:
                        best_score = score
                        best_iou = iou
                        best_params = (az, el, rl, fx)

    az_b, el_b, rl_b, fx_b = best_params
    rot_best = _rotation_matrix_az_el_roll(az_b, el_b, rl_b)

    # Compute exact mapping onto full (gw, gh) image coordinates
    proj_full = centered @ rot_best[:2, :].T
    if fx_b:
        proj_full[:, 0] = -proj_full[:, 0]
    u_min, v_min = proj_full.min(axis=0)
    u_max, v_max = proj_full.max(axis=0)
    span_u = max(float(u_max - u_min), 1e-6)
    span_v = max(float(v_max - v_min), 1e-6)

    tys, txs = np.where(fg_mask)
    tu0, tu1 = float(txs.min()), float(txs.max()) + 1.0
    tv0, tv1 = float(tys.min()), float(tys.max()) + 1.0
    t_cu = (tu0 + tu1) * 0.5
    t_cv = (tv0 + tv1) * 0.5
    m_cu = (u_min + u_max) * 0.5
    m_cv = (v_min + v_max) * 0.5
    scale = min((tu1 - tu0) / span_u, (tv1 - tv0) / span_v)

    return CameraMatch(
        rot_3x3=rot_best,
        scale=float(scale),
        offset_u=float(t_cu),
        offset_v=float(t_cv),
        flip_x=bool(fx_b),
        iou=round(float(best_iou), 4),
        img_w=gw,
        img_h=gh,
    )


def _project_points_to_image(
    pts: np.ndarray,
    mesh_center: np.ndarray,
    cam: CameraMatch,
    proj_center_uv: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points into (u_px, v_px, cam_depth_mm)."""
    centered = pts - mesh_center
    cam_pts = centered @ cam.rot_3x3.T
    if cam.flip_x:
        cam_pts[:, 0] = -cam_pts[:, 0]
    m_cu, m_cv = proj_center_uv
    u = (cam_pts[:, 0] - m_cu) * cam.scale + cam.offset_u
    v = -(cam_pts[:, 1] - m_cv) * cam.scale + cam.offset_v
    return u, v, cam_pts[:, 2]


def _decimate_for_sculpt(mesh: trimesh.Trimesh, target_faces: int = 80_000) -> trimesh.Trimesh:
    """Normalize oversized meshes to ~80k faces for sharp detail + fast Manifold3D splitting."""
    if len(mesh.faces) <= target_faces + 10_000:
        return mesh.copy()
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
            targetfacenum=int(target_faces),
            preservenormal=True,
            preservetopology=True,
            planarquadric=True,
        )
        cm = ms.current_mesh()
        dec = _repair_watertight(trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=True))
        if len(dec.faces) >= 1000 and dec.is_watertight:
            return dec
    except Exception:
        pass
    return mesh.copy()


def _build_inward_extruded_patch_shell(
    mesh: trimesh.Trimesh,
    face_indices: np.ndarray,
    inlay_depth_mm: float = 1.6,
) -> trimesh.Trimesh:
    """Build a closed watertight solid volume extruding a surface patch inward along normals."""
    if len(face_indices) == 0:
        return trimesh.Trimesh()

    sub_faces_orig = np.asarray(mesh.faces[face_indices], dtype=np.int64)
    used_verts, inverse = np.unique(sub_faces_orig.ravel(), return_inverse=True)
    f_sub = inverse.reshape(-1, 3)

    v_sub = np.asarray(mesh.vertices[used_verts], dtype=np.float64)
    n_sub = np.asarray(mesh.vertex_normals[used_verts], dtype=np.float64)
    n_len = np.linalg.norm(n_sub, axis=1, keepdims=True)
    n_sub = np.divide(n_sub, np.maximum(n_len, 1e-8))

    v_out = v_sub + 0.18 * n_sub
    v_in = v_sub - float(inlay_depth_mm) * n_sub
    n_v = len(v_sub)
    vertices = np.vstack([v_out, v_in])

    # Identify directed boundary edges (a -> b) whose reverse (b -> a) is NOT present in f_sub
    edges = np.vstack(
        [
            f_sub[:, [0, 1]],
            f_sub[:, [1, 2]],
            f_sub[:, [2, 0]],
        ]
    )
    # Encode directed edge as uint64 key for fast O(E log E) matching
    stride = np.uint64(n_v + 1)
    fwd_keys = edges[:, 0].astype(np.uint64) * stride + edges[:, 1].astype(np.uint64)
    rev_keys = edges[:, 1].astype(np.uint64) * stride + edges[:, 0].astype(np.uint64)
    is_boundary = ~np.isin(rev_keys, fwd_keys)
    b_edges = edges[is_boundary]

    faces_list: list[np.ndarray] = [
        f_sub,
        f_sub[:, [0, 2, 1]] + n_v,
    ]
    if len(b_edges):
        a = b_edges[:, 0]
        b = b_edges[:, 1]
        faces_list.append(np.column_stack([b, a, a + n_v]))
        faces_list.append(np.column_stack([b, a + n_v, b + n_v]))

    shell = trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces_list), process=True)
    shell = _repair_watertight(shell)
    return shell


def colorize_and_sculpt_3d_mesh(
    mesh: trimesh.Trimesh,
    image_path: str | Path,
    cutout_path: str | Path | None,
    plan: vision_director.Vision3DPlan,
    inlay_depth_mm: float = 1.6,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Register photo to 3D mesh, carve/raise surface relief, and split into watertight AMS color shells."""
    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("vision", 82, "3D model fotoğraf açısıyla hizalanıyor ve yüzey detayları oyuluyor...")

    rgba, resolved_cutout = _prepare_clean_cutout_rgba(image_path=image_path, cutout_path=cutout_path)
    seg = segment_image_to_ams_labels(rgba, plan=plan, max_grid=384)
    rgb = seg["rgb"]
    fg_mask = seg["fg_mask"]
    label_map = seg["label_map"]
    gh, gw = fg_mask.shape

    work = _decimate_for_sculpt(mesh, target_faces=80_000)
    verts = np.asarray(work.vertices, dtype=np.float64)
    mesh_center = verts.mean(axis=0)

    cam = align_mesh_to_cutout_camera(work, fg_mask)
    centered = verts - mesh_center
    cam_verts = centered @ cam.rot_3x3.T
    if cam.flip_x:
        cam_verts[:, 0] = -cam_verts[:, 0]
    proj_center_uv = (
        float((cam_verts[:, 0].min() + cam_verts[:, 0].max()) * 0.5),
        float((cam_verts[:, 1].min() + cam_verts[:, 1].max()) * 0.5),
    )

    u_v, v_v, depth_v = _project_points_to_image(verts, mesh_center, cam, proj_center_uv)

    # Build 256x256 front Z-buffer over vertices, triangle centers, and all 3 edge midpoints
    zb_n = 256
    z_buf = np.full((zb_n, zb_n), -float("inf"), dtype=np.float64)
    f_centers = np.asarray(work.triangles_center, dtype=np.float64)
    u_fc, v_fc, depth_fc = _project_points_to_image(f_centers, mesh_center, cam, proj_center_uv)

    f_idx_arr = np.asarray(work.faces, dtype=np.int64)
    u_m01 = 0.5 * (u_v[f_idx_arr[:, 0]] + u_v[f_idx_arr[:, 1]])
    v_m01 = 0.5 * (v_v[f_idx_arr[:, 0]] + v_v[f_idx_arr[:, 1]])
    d_m01 = 0.5 * (depth_v[f_idx_arr[:, 0]] + depth_v[f_idx_arr[:, 1]])
    u_m12 = 0.5 * (u_v[f_idx_arr[:, 1]] + u_v[f_idx_arr[:, 2]])
    v_m12 = 0.5 * (v_v[f_idx_arr[:, 1]] + v_v[f_idx_arr[:, 2]])
    d_m12 = 0.5 * (depth_v[f_idx_arr[:, 1]] + depth_v[f_idx_arr[:, 2]])
    u_m20 = 0.5 * (u_v[f_idx_arr[:, 2]] + u_v[f_idx_arr[:, 0]])
    v_m20 = 0.5 * (v_v[f_idx_arr[:, 2]] + v_v[f_idx_arr[:, 0]])
    d_m20 = 0.5 * (depth_v[f_idx_arr[:, 2]] + depth_v[f_idx_arr[:, 0]])

    all_u = np.concatenate([u_v, u_fc, u_m01, u_m12, u_m20])
    all_v = np.concatenate([v_v, v_fc, v_m01, v_m12, v_m20])
    all_d = np.concatenate([depth_v, depth_fc, d_m01, d_m12, d_m20])
    zx = np.clip(np.round(all_u * (zb_n - 1) / max(gw - 1, 1)).astype(np.int32), 0, zb_n - 1)
    zy = np.clip(np.round(all_v * (zb_n - 1) / max(gh - 1, 1)).astype(np.int32), 0, zb_n - 1)
    np.maximum.at(z_buf, (zy, zx), all_d)
    z_buf_smooth = ndimage.maximum_filter(z_buf, size=3)

    depth_span = max(float(depth_v.max() - depth_v.min()), 1.0)
    depth_tol = min(3.2, max(1.2, 0.022 * depth_span))

    # Build physical relief displacement map only when surface detail sculpting is requested
    palette = plan.ams_palette
    raw_strength = float(np.clip(plan.surface_detail_strength, 0.0, 1.0))
    if raw_strength >= 0.25:
        zone_offsets = np.array([float(p.get("relief_offset_mm", 0.0)) for p in palette], dtype=np.float32)
        sem_disp = np.where(fg_mask, zone_offsets[np.clip(label_map, 0, len(palette) - 1)], 0.0)
        sem_disp = ndimage.gaussian_filter(sem_disp, sigma=1.6) * raw_strength

        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        luma = clahe.apply(gray_u8).astype(np.float32) / 255.0
        luma_s = ndimage.gaussian_filter(luma, sigma=1.0)
        luma_mean = ndimage.gaussian_filter(luma_s, sigma=9.0)
        micro_disp = (luma_s - luma_mean) * (1.25 * raw_strength)

        disp_map = np.where(fg_mask, np.clip(sem_disp + micro_disp, -1.8, 1.2), 0.0).astype(np.float32)
        disp_map = ndimage.gaussian_filter(disp_map, sigma=1.0)

        v_norms = np.asarray(work.vertex_normals, dtype=np.float64)
        cam_v_norms = v_norms @ cam.rot_3x3.T
        if cam.flip_x:
            cam_v_norms[:, 0] = -cam_v_norms[:, 0]

        v_zx = np.clip(np.round(u_v * (zb_n - 1) / max(gw - 1, 1)).astype(np.int32), 0, zb_n - 1)
        v_zy = np.clip(np.round(v_v * (zb_n - 1) / max(gh - 1, 1)).astype(np.int32), 0, zb_n - 1)
        v_px = np.clip(np.round(u_v).astype(np.int32), 0, gw - 1)
        v_py = np.clip(np.round(v_v).astype(np.int32), 0, gh - 1)

        in_fg_v = fg_mask[v_py, v_px]
        facing_v = cam_v_norms[:, 2] > 0.15
        not_occluded_v = depth_v >= (z_buf_smooth[v_zy, v_zx] - depth_tol)
        vis_v = in_fg_v & facing_v & not_occluded_v

        ang_weight = np.clip((cam_v_norms[:, 2] - 0.15) / 0.35, 0.0, 1.0)
        v_disp = np.where(vis_v, disp_map[v_py, v_px] * ang_weight, 0.0)

        verts_new = verts + v_disp[:, None] * v_norms
        bed_mask = verts[:, 2] <= 0.35
        verts_new[bed_mask, 2] = np.maximum(verts_new[bed_mask, 2], verts[bed_mask, 2])
        verts_new[:, 2] = np.maximum(verts_new[:, 2], 0.0)

        sculpted = trimesh.Trimesh(vertices=verts_new, faces=np.asarray(work.faces), process=False)
        moved_mask = np.abs(v_disp) > 1e-4
        if np.any(moved_mask):
            try:
                adj_v = sculpted.vertex_neighbors
                smoothed_v = verts_new.copy()
                for vi in np.where(moved_mask)[0]:
                    nb = adj_v[vi]
                    if len(nb) > 0:
                        smoothed_v[vi] = 0.72 * verts_new[vi] + 0.28 * verts_new[nb].mean(axis=0)
                smoothed_v[bed_mask, 2] = np.maximum(smoothed_v[bed_mask, 2], verts[bed_mask, 2])
                smoothed_v[:, 2] = np.maximum(smoothed_v[:, 2], 0.0)
                sculpted = trimesh.Trimesh(vertices=smoothed_v, faces=np.asarray(work.faces), process=True)
            except Exception:
                pass
        sculpted = _repair_watertight(sculpted)
        if not sculpted.is_watertight:
            sculpted = work.copy()
    else:
        sculpted = work.copy()

    # Re-evaluate face visibility and assign AMS color labels cleanly
    if progress_cb:
        progress_cb("color", 88, "4 renkli Bambu Studio AMS kabukları bölünüyor...")

    sc_centers = np.asarray(sculpted.triangles_center, dtype=np.float64)
    sc_fnorms = np.asarray(sculpted.face_normals, dtype=np.float64)
    cam_fnorms = sc_fnorms @ cam.rot_3x3.T
    if cam.flip_x:
        cam_fnorms[:, 0] = -cam_fnorms[:, 0]

    u_f, v_f, d_f = _project_points_to_image(sc_centers, mesh_center, cam, proj_center_uv)
    f_zx = np.clip(np.round(u_f * (zb_n - 1) / max(gw - 1, 1)).astype(np.int32), 0, zb_n - 1)
    f_zy = np.clip(np.round(v_f * (zb_n - 1) / max(gh - 1, 1)).astype(np.int32), 0, zb_n - 1)
    f_px = np.clip(np.round(u_f).astype(np.int32), 0, gw - 1)
    f_py = np.clip(np.round(v_f).astype(np.int32), 0, gh - 1)

    vis_f = (
        fg_mask[f_py, f_px]
        & (cam_fnorms[:, 2] > 0.14)
        & (d_f >= (z_buf_smooth[f_zy, f_zx] - depth_tol))
    )

    outer_idx = max(0, min(len(palette) - 1, int(plan.outer_shell_slot) - 1))
    face_labels = np.full(len(sculpted.faces), outer_idx, dtype=np.int32)
    face_labels[vis_f] = np.clip(label_map[f_py[vis_f], f_px[vis_f]], 0, len(palette) - 1)

    # Connected rim-bounded cavity propagation onto occluded inner vessel walls (excludes outer handles)
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        pairs = sculpted.face_adjacency
        n_f = len(face_labels)
        k_num = len(palette)

        radial_xy = sc_centers[:, :2] - mesh_center[:2]
        r_xy = np.linalg.norm(radial_xy, axis=1)
        r_lim = float(
            np.percentile(
                np.linalg.norm(np.asarray(sculpted.vertices)[:, :2] - mesh_center[:2], axis=1),
                78,
            )
        )
        inward_dot = (radial_xy[:, 0] * sc_fnorms[:, 0] + radial_xy[:, 1] * sc_fnorms[:, 1]) / np.maximum(r_xy, 1e-6)
        interior_facing = (
            (inward_dot < -0.35)
            & (r_xy < r_lim)
            & (sc_centers[:, 2] > float(sculpted.bounds[0][2]) + 3.0)
        )
        vis_interior = vis_f & interior_facing
        if int(vis_interior.sum()) >= 30:
            int_counts = np.bincount(face_labels[vis_interior], minlength=k_num)
            int_counts_non_outer = int_counts.copy()
            int_counts_non_outer[outer_idx] = 0
            cav_idx = int(np.argmax(int_counts_non_outer))
            if int_counts_non_outer[cav_idx] >= 0.40 * int(vis_interior.sum()):
                same_int = interior_facing[pairs[:, 0]] & interior_facing[pairs[:, 1]]
                sub_int = pairs[same_int]
                int_adj = csr_matrix(
                    (np.ones(len(sub_int), dtype=np.int8), (sub_int[:, 0], sub_int[:, 1])),
                    shape=(n_f, n_f),
                )
                _, int_comp = connected_components(int_adj, directed=False)
                seed_comps = np.unique(int_comp[vis_interior & (face_labels == cav_idx)])
                in_cav_comp = np.isin(int_comp, seed_comps)
                face_labels[(~vis_f) & interior_facing & in_cav_comp] = cav_idx

        # 6 iterations of face-adjacency majority smoothing to clean jagged color borders
        for _ in range(6):
            votes = np.zeros((n_f, k_num), dtype=np.int32)
            np.add.at(votes, (np.arange(n_f), face_labels), 2)
            np.add.at(votes, (pairs[:, 0], face_labels[pairs[:, 1]]), 1)
            np.add.at(votes, (pairs[:, 1], face_labels[pairs[:, 0]]), 1)
            face_labels = np.argmax(votes, axis=1).astype(np.int32)

        # Connected-component island pruning to eliminate tiny speckled color patches
        min_island = (
            max(45, int(0.006 * n_f))
            if raw_strength < 0.25
            else max(20, int(0.0015 * n_f))
        )
        for k_chk in range(k_num):
            k_mask = face_labels == k_chk
            if not np.any(k_mask):
                continue
            same = k_mask[pairs[:, 0]] & k_mask[pairs[:, 1]]
            sub_p = pairs[same]
            adj_mat = csr_matrix(
                (np.ones(len(sub_p), dtype=np.int8), (sub_p[:, 0], sub_p[:, 1])),
                shape=(n_f, n_f),
            )
            _, comp_ids = connected_components(adj_mat, directed=False)
            k_indices = np.where(k_mask)[0]
            k_comps = comp_ids[k_indices]
            u_c, c_counts = np.unique(k_comps, return_counts=True)
            for cid, csz in zip(u_c, c_counts):
                if csz < min_island:
                    isl_faces = k_indices[k_comps == cid]
                    border = np.isin(pairs[:, 0], isl_faces) ^ np.isin(pairs[:, 1], isl_faces)
                    if np.any(border):
                        nb_faces = np.concatenate(
                            [
                                pairs[border & (~np.isin(pairs[:, 0], isl_faces)), 0],
                                pairs[border & (~np.isin(pairs[:, 1], isl_faces)), 1],
                            ]
                        )
                        nb_lbls = face_labels[nb_faces]
                        nb_lbls = nb_lbls[nb_lbls != k_chk]
                        if len(nb_lbls):
                            face_labels[isl_faces] = int(np.bincount(nb_lbls).argmax())
    except Exception:
        pass

    counts = np.bincount(face_labels, minlength=len(palette))
    base_idx = outer_idx if counts[outer_idx] >= len(face_labels) * 0.12 else int(np.argmax(counts))

    # Split into watertight multi-material solids via Manifold3D with wall-safe inlay depth
    shell_depth_mm = min(float(inlay_depth_mm), max(0.9, 0.015 * float(np.min(sculpted.extents))))
    parts: list[dict[str, Any]] = []
    try:
        remaining_man = _trimesh_to_manifold(sculpted)
        min_patch_faces = max(25, int(len(face_labels) * 0.002))

        for k in range(len(palette)):
            if k == base_idx:
                continue
            f_idx = np.where(face_labels == k)[0]
            if len(f_idx) < min_patch_faces:
                continue
            try:
                patch_shell = _build_inward_extruded_patch_shell(
                    sculpted, f_idx, inlay_depth_mm=shell_depth_mm
                )
                if len(patch_shell.faces) < 12:
                    continue
                s_man = _trimesh_to_manifold(patch_shell)
                if s_man.status() != m3d.Error.NoError or s_man.is_empty():
                    continue
                part_man = remaining_man ^ s_man
                if part_man.is_empty():
                    continue
                part_mesh = _manifold_to_trimesh(part_man)
                if len(part_mesh.faces) < 12 or abs(float(part_mesh.volume)) < 1.0:
                    continue
                remaining_man = remaining_man - part_man
                parts.append(
                    {
                        "name": f"AMS {k + 1} - {palette[k]['name_tr']}",
                        "mesh": part_mesh,
                        "color_hex": palette[k]["hex"],
                        "extruder": k + 1,
                    }
                )
            except Exception:
                continue

        base_mesh = _manifold_to_trimesh(remaining_man)
        if len(base_mesh.faces) >= 12 and abs(float(base_mesh.volume)) >= 1.0:
            parts.append(
                {
                    "name": f"AMS {base_idx + 1} - {palette[base_idx]['name_tr']}",
                    "mesh": base_mesh,
                    "color_hex": palette[base_idx]["hex"],
                    "extruder": base_idx + 1,
                }
            )
        else:
            parts = []
    except Exception:
        parts = []

    if not parts:
        parts = [
            {
                "name": f"AMS 1 - {palette[base_idx]['name_tr']}",
                "mesh": sculpted,
                "color_hex": palette[base_idx]["hex"],
                "extruder": 1,
            }
        ]
    else:
        parts.sort(key=lambda p: int(p["extruder"]))
        for idx, p in enumerate(parts):
            p["extruder"] = idx + 1
            raw_title = str(p["name"]).split(" - ", 1)[-1]
            p["name"] = f"AMS {idx + 1} - {raw_title}"

    glb_scene = _build_colored_glb_scene(parts)
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "parts": parts,
        "fused_mesh": sculpted,
        "glb_scene": glb_scene,
        "cutout_path": resolved_cutout,
        "camera_iou": cam.iou,
        "telemetry": {
            "color_sculpt_sec": elapsed,
            "camera_iou": cam.iou,
            "part_count": len(parts),
        },
    }
