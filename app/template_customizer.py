"""3D Mold/Template + Custom Design Engine (1:1 mm Preserved, Cutout-Safe Conformal CSG)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from app import local_hunyuan3d, local_triposg

SURFACE_SIDE_AUTO = "auto"
SURFACE_SIDES = ("+Z", "-Z", "+Y", "-Y", "+X", "-X")

SURFACE_SIDE_LABELS: dict[str, str] = {
    "+Z": "Üst Yüzey (+Z)",
    "-Z": "Alt / Sırt Yüzeyi (-Z — Kılıf Arkası)",
    "+Y": "Ön Yüzey (+Y)",
    "-Y": "Arka Yüzey (-Y)",
    "+X": "Sağ Yüzey (+X)",
    "-X": "Sol Yüzey (-X)",
}

APPLY_MODES = ("inlay", "emboss", "engrave", "sculpture_3d")


def _clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Merge duplicate STL vertices and repair winding/normals without altering millimeter dimensions."""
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


def load_template_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    """Load an STL/3MF/OBJ/GLB template at exact 1:1 mm scale, centered in XY with min Z=0."""
    path = Path(mesh_path)
    if not path.exists():
        raise FileNotFoundError(f"3D kalıp dosyası bulunamadı: {path}")

    loaded = trimesh.load(str(path), process=True)
    if isinstance(loaded, trimesh.Scene):
        dumped = loaded.dump(concatenate=False)
        geoms = [
            g for g in dumped if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        if not geoms:
            raise ValueError("Kalıp dosyasında geçerli 3D üçgen geometri bulunamadı.")
        mesh = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f"Desteklenmeyen 3D dosya türü: {path.suffix}")

    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError("Yüklenen 3D kalıp dosyası boş.")

    mesh = _clean_mesh(mesh)
    bounds = mesh.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    mesh.apply_translation([-center_xy[0], -center_xy[1], -bounds[0][2]])
    return mesh


def _side_rotation_matrix(side: str) -> np.ndarray:
    """Return proper upright right-handed 4x4 rotation mapping exterior `side` onto +Z (+w)."""
    rot_3x3: dict[str, list[list[float]]] = {
        "+Z": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "-Z": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        "-Y": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        "+Y": [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        "+X": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        "-X": [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
    }
    if side not in rot_3x3:
        raise ValueError(f"Geçersiz yüzey yönü: {side}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rot_3x3[side], dtype=np.float64)
    return mat


def detect_best_surface(mesh: trimesh.Trimesh) -> tuple[str, dict[str, float]]:
    """Detect the dominant outer printable face (+Z/-Z/+Y/-Y/+X/-X) from projected outer band area."""
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)

    scores: dict[str, float] = {}
    for side in SURFACE_SIDES:
        rot = _side_rotation_matrix(side)[:3, :3]
        w_verts = verts @ rot[2]
        w_min, w_max = float(w_verts.min()), float(w_verts.max())
        w_span = max(w_max - w_min, 1e-3)
        w_band = w_max - max(1.8, 0.14 * w_span)

        n_w = normals @ rot[2]
        c_w = centers @ rot[2]
        sel = (n_w > 0.65) & (c_w >= w_band)
        scores[side] = float(np.sum(areas[sel] * n_w[sel])) if np.any(sel) else 0.0

    best_side = max(SURFACE_SIDES, key=lambda s: scores[s])
    if best_side == "-Z" and scores["+Z"] >= 0.98 * scores["-Z"] and scores["-Z"] > 0:
        best_side = "+Z"

    return best_side, {k: round(v, 2) for k, v in scores.items()}


def inspect_template_mesh(
    mesh_path: str | Path,
    preview_glb_path: str | Path,
) -> dict[str, Any]:
    """Load a template mesh at 1:1 scale, detect its primary design surface, and export a GLB preview."""
    mesh = load_template_mesh(mesh_path)
    best_side, scores = detect_best_surface(mesh)

    out_glb = Path(preview_glb_path)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="Kalip_Govde", geom_name="Kalip_Govde")
    scene.export(out_glb)

    ext = tuple(round(float(v), 2) for v in mesh.extents)
    return {
        "dimensions_mm": list(ext),
        "face_count": int(len(mesh.faces)),
        "vertex_count": int(len(mesh.vertices)),
        "is_watertight": bool(mesh.is_watertight),
        "detected_side": best_side,
        "detected_side_label": SURFACE_SIDE_LABELS.get(best_side, best_side),
        "surface_scores": scores,
        "preview_glb_path": str(out_glb),
    }


def _rasterize_tris_w(
    tris: np.ndarray,
    u_min: float,
    v_max: float,
    step_mm: float,
    H: int,
    W: int,
    mode: str = "max",
    cap_above: np.ndarray | None = None,
) -> np.ndarray:
    """Fast hybrid pure-NumPy barycentric triangle rasterizer returning (H, W) height map."""
    init_val = -np.inf if mode == "max" else np.inf
    out = np.full((H, W), init_val, dtype=np.float64)
    if len(tris) == 0:
        return out

    tu = tris[:, :, 0]
    tv = tris[:, :, 1]
    tw = tris[:, :, 2]

    tri_u_min = np.min(tu, axis=1)
    tri_u_max = np.max(tu, axis=1)
    tri_v_min = np.min(tv, axis=1)
    tri_v_max = np.max(tv, axis=1)

    c0 = np.clip(np.floor((tri_u_min - u_min) / step_mm).astype(np.int32), 0, W - 1)
    c1 = np.clip(np.floor((tri_u_max - u_min) / step_mm).astype(np.int32), 0, W - 1)
    r0 = np.clip(np.floor((v_max - tri_v_max) / step_mm).astype(np.int32), 0, H - 1)
    r1 = np.clip(np.floor((v_max - tri_v_min) / step_mm).astype(np.int32), 0, H - 1)

    single_px = (c0 == c1) & (r0 == r1)
    if np.any(single_px):
        sr = r0[single_px]
        sc = c0[single_px]
        sw = np.mean(tw[single_px], axis=1)
        if cap_above is not None:
            valid = sw < (cap_above[sr, sc] - 0.15)
            sr, sc, sw = sr[valid], sc[valid], sw[valid]
        if len(sw):
            if mode == "max":
                np.maximum.at(out, (sr, sc), sw)
            else:
                np.minimum.at(out, (sr, sc), sw)

    multi_idx = np.where(~single_px)[0]
    if len(multi_idx) == 0:
        return out

    u0, u1, u2 = tu[multi_idx, 0], tu[multi_idx, 1], tu[multi_idx, 2]
    v0, v1, v2 = tv[multi_idx, 0], tv[multi_idx, 1], tv[multi_idx, 2]
    w0, w1, w2 = tw[multi_idx, 0], tw[multi_idx, 1], tw[multi_idx, 2]
    denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)

    eps = -1e-4
    for k in range(len(multi_idx)):
        d = float(denom[k])
        if abs(d) < 1e-10:
            continue
        inv_d = 1.0 / d
        idx = multi_idx[k]
        cc0, cc1 = int(c0[idx]), int(c1[idx])
        rr0, rr1 = int(r0[idx]), int(r1[idx])

        cs = np.arange(cc0, cc1 + 1, dtype=np.float64)
        rs = np.arange(rr0, rr1 + 1, dtype=np.float64)
        pu = u_min + (cs + 0.5) * step_mm
        pv = v_max - (rs + 0.5) * step_mm
        gu, gv = np.meshgrid(pu, pv)

        l0 = ((v1[k] - v2[k]) * (gu - u2[k]) + (u2[k] - u1[k]) * (gv - v2[k])) * inv_d
        l1 = ((v2[k] - v0[k]) * (gu - u2[k]) + (u0[k] - u2[k]) * (gv - v2[k])) * inv_d
        l2 = 1.0 - l0 - l1

        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        if not np.any(inside):
            continue

        w_vals = (l0 * w0[k] + l1 * w1[k] + l2 * w2[k])[inside]
        rr_i, cc_i = np.where(inside)
        rr_abs = rr0 + rr_i
        cc_abs = cc0 + cc_i

        if cap_above is not None:
            keep = w_vals < (cap_above[rr_abs, cc_abs] - 0.15)
            if not np.any(keep):
                continue
            w_vals = w_vals[keep]
            rr_abs = rr_abs[keep]
            cc_abs = cc_abs[keep]

        if mode == "max":
            out[rr_abs, cc_abs] = np.maximum(out[rr_abs, cc_abs], w_vals)
        else:
            out[rr_abs, cc_abs] = np.minimum(out[rr_abs, cc_abs], w_vals)

    return out


def _rasterize_surface_w(
    mesh_local: trimesh.Trimesh,
    max_grid: int = 240,
    edge_margin_mm: float = 1.2,
) -> dict[str, Any]:
    """Rasterize exterior +w heightmap, back-wall thickness, and cutout-safe printable mask."""
    verts = np.asarray(mesh_local.vertices, dtype=np.float64)
    tris = np.asarray(mesh_local.triangles, dtype=np.float64)
    normals = np.asarray(mesh_local.face_normals, dtype=np.float64)

    u_min, v_min = float(verts[:, 0].min()), float(verts[:, 1].min())
    u_max, v_max = float(verts[:, 0].max()), float(verts[:, 1].max())
    w_min, w_max = float(verts[:, 2].min()), float(verts[:, 2].max())

    u_span = max(u_max - u_min, 1e-3)
    v_span = max(v_max - v_min, 1e-3)
    w_span = max(w_max - w_min, 1e-3)

    step_mm = max(u_span, v_span) / float(max_grid)
    W = max(16, int(np.ceil(u_span / step_mm)))
    H = max(16, int(np.ceil(v_span / step_mm)))

    front_tris = tris[normals[:, 2] > 0.15]
    back_tris = tris[normals[:, 2] < -0.15]

    w_front = _rasterize_tris_w(front_tris, u_min, v_max, step_mm, H, W, mode="max")
    hit_mask = np.isfinite(w_front)
    if not np.any(hit_mask):
        raise ValueError("Seçilen yüzeyde yazdırılabilir dış geometri tespit edilemedi.")

    w_outer_ref = float(np.percentile(w_front[hit_mask], 95))
    max_curve_drop = max(3.5, min(14.0, 0.35 * w_span))
    surface_mask = hit_mask & (w_front >= (w_outer_ref - max_curve_drop))

    # Measure local wall thickness directly behind w_front using back-facing walls
    w_back_high = _rasterize_tris_w(
        back_tris, u_min, v_max, step_mm, H, W, mode="max", cap_above=w_front
    )
    default_thick = max(0.8, min(2.2, w_span * 0.45))
    valid_back = surface_mask & np.isfinite(w_back_high)
    thickness_mm = np.full((H, W), default_thick, dtype=np.float64)
    thickness_mm[valid_back] = np.clip(
        w_front[valid_back] - w_back_high[valid_back], 0.4, w_span
    )

    # Erode surface_mask by edge_margin_mm so cutouts, ports, and outer rim never get covered
    margin_px = max(1, int(round(edge_margin_mm / step_mm)))
    struct = ndimage.generate_binary_structure(2, 1)
    safe_mask = ndimage.binary_erosion(surface_mask, structure=struct, iterations=margin_px)
    if int(safe_mask.sum()) < 36:
        safe_mask = surface_mask.copy()

    # Edge coordinate arrays (H+1, W+1) in local (u, v) plane
    vy, vx = np.mgrid[0 : H + 1, 0 : W + 1]
    u_edges = u_min + vx.astype(np.float64) * step_mm
    v_edges = v_max - vy.astype(np.float64) * step_mm

    return {
        "H": H,
        "W": W,
        "u_min": u_min,
        "v_max": v_max,
        "step_mm": step_mm,
        "w_min": w_min,
        "w_max": w_max,
        "w_outer_ref": w_outer_ref,
        "w_front": w_front,
        "surface_mask": surface_mask,
        "safe_mask": safe_mask,
        "thickness_mm": thickness_mm,
        "u_edges": u_edges,
        "v_edges": v_edges,
    }


def _find_smart_placement_box(
    safe_mask: np.ndarray, fit_mode: str = "smart_center"
) -> tuple[int, int, int, int]:
    """Find largest unobstructed axis-aligned rectangle (or full bbox) inside safe_mask."""
    ys, xs = np.where(safe_mask)
    if len(ys) == 0:
        raise ValueError("Kalıp üzerinde tasarım yerleştirilebilecek güvenli alan bulunamadı.")

    full_box = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
    if fit_mode == "full_cover":
        return full_box

    # O(H * W) exact largest axis-aligned inscribed rectangle in binary mask
    H, W = safe_mask.shape
    heights = np.zeros(W + 1, dtype=np.int32)
    best_score = -1.0
    best_rect = full_box

    for r in range(H):
        row = safe_mask[r]
        heights[:W] = np.where(row, heights[:W] + 1, 0)
        stack: list[int] = []
        for c in range(W + 1):
            cur_h = int(heights[c])
            while stack and int(heights[stack[-1]]) > cur_h:
                h_rect = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                w_rect = c - left
                area = h_rect * w_rect
                # Slight preference for balanced aspect ratios over skinny edge slivers
                if area > 0:
                    aspect_penalty = min(h_rect, w_rect) / max(h_rect, w_rect)
                    score = float(area) * (0.85 + 0.15 * aspect_penalty)
                    if score > best_score:
                        best_score = score
                        best_rect = (r - h_rect + 1, r + 1, left, c)
            stack.append(c)

    if best_score <= 0:
        return full_box
    return best_rect


def _extract_design_mask_and_height(
    image_path: str | Path,
    extract_mode: str = "auto",
    invert: bool = False,
    apply_mode: str = "inlay",
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Extract binary mask and normalized 0..1 heightmap from a logo/graphic or photo."""
    with Image.open(image_path) as src:
        img = src.copy()

    w0, h0 = img.size
    max_side = 512
    if max(w0, h0) > max_side:
        scale = max_side / float(max(w0, h0))
        img = img.resize(
            (max(32, int(round(w0 * scale))), max(32, int(round(h0 * scale)))),
            Image.Resampling.LANCZOS,
        )

    rgba_arr = np.asarray(img.convert("RGBA"))
    alpha = rgba_arr[..., 3]
    has_meaningful_alpha = float(np.mean(alpha < 240)) > 0.03 and int(np.sum(alpha > 128)) > 64

    rgb = rgba_arr[..., :3].astype(np.float32)
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0

    # Detect graphic/logo vs natural photo when extract_mode == "auto"
    is_logo = False
    if extract_mode == "logo_flat":
        is_logo = True
    elif extract_mode == "auto":
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        border_std = float(np.mean(np.std(border, axis=0)))
        bimodal_share = float(np.mean((luma < 0.22) | (luma > 0.78)))
        if (has_meaningful_alpha and bimodal_share > 0.65) or (
            border_std < 18.0 and bimodal_share > 0.72
        ):
            is_logo = True

    cutout_saved = ""
    if has_meaningful_alpha:
        mask = alpha > 120
        if invert:
            ys, xs = np.where(mask)
            if len(ys):
                pad_mask = np.zeros_like(mask)
                pad_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = True
                mask = pad_mask & (~mask)
    elif is_logo:
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg_rgb = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg_rgb, axis=-1)
        b_dist = np.concatenate([dist[0, :], dist[-1, :], dist[:, 0], dist[:, -1]])
        thresh = max(18.0, float(np.percentile(b_dist, 98)) + 8.0)
        mask = dist > thresh
        if invert:
            mask = ~mask
    else:
        rgba_cut = local_hunyuan3d.prepare_rgba_input(str(image_path))
        rgba_cut = rgba_cut.resize(img.size, Image.Resampling.LANCZOS)
        cut_arr = np.asarray(rgba_cut.convert("RGBA"))
        rgb = cut_arr[..., :3].astype(np.float32)
        luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
        mask = cut_arr[..., 3] > 120

    if int(mask.sum()) < 24:
        raise ValueError("Tasarım görselinden geçerli bir şekil/siluet çıkarılamadı.")

    # Convert natural photos into high-contrast graphic stencils for flat AMS inlays
    want_photo_stencil = (not is_logo) and (
        extract_mode == "photo_stencil"
        or (extract_mode == "auto" and apply_mode == "inlay")
    )

    is_flat = is_logo
    if want_photo_stencil:
        fg_mask = mask.copy()
        ys_fg, xs_fg = np.where(fg_mask)
        fg_h = max(1, int(ys_fg.max() - ys_fg.min() + 1))
        fg_w = max(1, int(xs_fg.max() - xs_fg.min() + 1))

        luma_u8 = np.clip(luma * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        luma_eq = clahe.apply(luma_u8)

        block_sz = max(15, (min(fg_h, fg_w) // 12) | 1)
        adapt = (
            cv2.adaptiveThreshold(
                luma_eq,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block_sz,
                5,
            )
            > 0
        )
        tonal_thresh = float(np.percentile(luma_eq[fg_mask], 42))
        tonal = luma_eq <= tonal_thresh
        interior = (adapt | tonal) & fg_mask
        if invert:
            interior = fg_mask & (~interior)

        ring_px = max(3, int(round(min(fg_h, fg_w) * 0.028)))
        struct = ndimage.generate_binary_structure(2, 1)
        eroded = ndimage.binary_erosion(fg_mask, structure=struct, iterations=ring_px)
        outer_ring = fg_mask & (~eroded)
        stencil = interior | outer_ring
        stencil = ndimage.binary_closing(stencil, structure=struct, iterations=1)
        stencil = ndimage.binary_opening(stencil, structure=struct, iterations=1)
        if int(stencil.sum()) >= max(64, int(fg_mask.sum() * 0.14)):
            mask = stencil
        is_flat = True

    # Save debug cutout PNG into input_images/cutouts for UI preview
    cutout_dir = Path(__file__).resolve().parent.parent / "input_images" / "cutouts"
    cutout_dir.mkdir(parents=True, exist_ok=True)
    cut_preview_p = cutout_dir / f"design_cutout_{int(time.time())}.png"
    out_rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    out_rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out_rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    Image.fromarray(out_rgba, mode="RGBA").save(cut_preview_p, format="PNG")
    cutout_saved = str(cut_preview_p)

    # Crop tightly around design mask
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    mask_crop = mask[y0:y1, x0:x1].copy()
    luma_crop = luma[y0:y1, x0:x1].copy()

    if is_flat:
        height_crop = np.where(mask_crop, 1.0, 0.0).astype(np.float64)
    else:
        luma_u8_c = np.clip(luma_crop * 255.0, 0, 255).astype(np.uint8)
        clahe_c = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
        eq_f = clahe_c.apply(luma_u8_c).astype(np.float64) / 255.0
        fg_vals = eq_f[mask_crop]
        lo = float(np.percentile(fg_vals, 3))
        hi = max(lo + 0.08, float(np.percentile(fg_vals, 97)))
        clahe_norm = np.clip((eq_f - lo) / (hi - lo), 0.0, 1.0)
        if invert:
            clahe_norm = 1.0 - clahe_norm

        sharp = clahe_norm + 0.45 * (clahe_norm - ndimage.gaussian_filter(clahe_norm, sigma=1.2))
        sharp = np.clip(sharp, 0.0, 1.0)
        grad = np.hypot(*np.gradient(ndimage.gaussian_filter(clahe_norm, sigma=0.8)))
        edge_relief = np.clip(grad * 2.4, 0.0, 1.0)

        dist_in = ndimage.distance_transform_edt(mask_crop).astype(np.float64)
        norm_dist = dist_in / max(float(dist_in.max()), 1.0)
        h_val = 0.24 * (norm_dist ** 0.50) + 0.56 * sharp + 0.20 * edge_relief
        height_crop = np.where(mask_crop, np.clip(h_val, 0.18, 1.0), 0.0)

    return mask_crop, height_crop, is_flat, cutout_saved


def _fix_diagonal_mask_touches(mask: np.ndarray) -> np.ndarray:
    """Prevent non-manifold pinch vertices where two diagonal active cells meet."""
    fixed = mask.copy()
    changed = True
    while changed:
        changed = False
        diag_a = fixed[:-1, :-1] & fixed[1:, 1:] & (~fixed[:-1, 1:]) & (~fixed[1:, :-1])
        diag_b = (~fixed[:-1, :-1]) & (~fixed[1:, 1:]) & fixed[:-1, 1:] & fixed[1:, :-1]
        if np.any(diag_a):
            ys, xs = np.where(diag_a)
            fixed[ys, xs + 1] = True
            changed = True
        if np.any(diag_b):
            ys, xs = np.where(diag_b)
            fixed[ys, xs] = True
            changed = True
    return fixed


def _sample_cell_to_corners(
    values: np.ndarray, mask: np.ndarray, fallback_val: float
) -> np.ndarray:
    """Average valid neighboring cell values onto (H+1, W+1) vertex corners cleanly."""
    clean_vals = np.where(mask, values, 0.0)
    pad_v = np.pad(clean_vals, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    pad_m = np.pad(
        mask.astype(np.float64), ((1, 1), (1, 1)), mode="constant", constant_values=0.0
    )
    csum = pad_v[:-1, :-1] + pad_v[:-1, 1:] + pad_v[1:, :-1] + pad_v[1:, 1:]
    ccnt = pad_m[:-1, :-1] + pad_m[:-1, 1:] + pad_m[1:, :-1] + pad_m[1:, 1:]
    return np.divide(
        csum,
        np.maximum(ccnt, 1.0),
        out=np.full_like(csum, fallback_val),
        where=ccnt > 0,
    )


def _build_conformal_grid_mesh(
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    w_bot_cell: np.ndarray,
    w_top_cell: np.ndarray,
    active_mask: np.ndarray,
) -> trimesh.Trimesh:
    """Build a strictly watertight manifold solid bounded by conformal w_bot..w_top surfaces."""
    mask = active_mask.copy()
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    mask = _fix_diagonal_mask_touches(mask)
    if not np.any(mask):
        raise ValueError("Yerleştirilen tasarım kalıp kenarları dışında kaldı.")

    rows, cols = mask.shape
    w_top_safe = np.maximum(w_top_cell, w_bot_cell + 0.15)
    fallback_top = float(np.median(w_top_safe[mask]))
    fallback_bot = float(np.median(w_bot_cell[mask]))

    w_top_v = _sample_cell_to_corners(w_top_safe, mask, fallback_top)
    w_bot_v = _sample_cell_to_corners(w_bot_cell, mask, fallback_bot)
    w_top_v = np.maximum(w_top_v, w_bot_v + 0.12)

    n_grid = (rows + 1) * (cols + 1)
    top_verts = np.column_stack([u_edges.ravel(), v_edges.ravel(), w_top_v.ravel()])
    bot_verts = np.column_stack([u_edges.ravel(), v_edges.ravel(), w_bot_v.ravel()])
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

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=True)
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def _place_design_onto_subgrid(
    design_mask: np.ndarray,
    design_height: np.ndarray,
    raster: dict[str, Any],
    w_front: np.ndarray,
    fit_mode: str,
    design_scale_pct: float,
    offset_x_mm: float,
    offset_y_mm: float,
    rotation_deg: float,
) -> dict[str, Any]:
    """Build a crisp high-res (~0.22 mm/px) conformal subgrid inside the safe placement box."""
    safe_mask = raster["safe_mask"]
    thickness_mm = raster["thickness_mm"]
    step_mm = float(raster["step_mm"])
    u_min = float(raster["u_min"])
    v_max = float(raster["v_max"])
    H, W = int(raster["H"]), int(raster["W"])

    r0, r1, c0, c1 = _find_smart_placement_box(safe_mask, fit_mode)
    box_u0 = u_min + c0 * step_mm
    box_u1 = u_min + c1 * step_mm
    box_v1 = v_max - r0 * step_mm
    box_v0 = v_max - r1 * step_mm
    box_u_span = max(2.0, box_u1 - box_u0)
    box_v_span = max(2.0, box_v1 - box_v0)

    m_img = Image.fromarray((design_mask.astype(np.uint8)) * 255, mode="L")
    h_img = Image.fromarray(
        np.clip(design_height * 255.0, 0, 255).astype(np.uint8), mode="L"
    )

    if abs(rotation_deg) > 0.1:
        m_img = m_img.rotate(
            float(rotation_deg), resample=Image.Resampling.BILINEAR, expand=True, fillcolor=0
        )
        h_img = h_img.rotate(
            float(rotation_deg), resample=Image.Resampling.BILINEAR, expand=True, fillcolor=0
        )
        arr_rot = np.asarray(m_img) > 127
        rys, rxs = np.where(arr_rot)
        if len(rys):
            bbox = (int(rxs.min()), int(rys.min()), int(rxs.max()) + 1, int(rys.max()) + 1)
            m_img = m_img.crop(bbox)
            h_img = h_img.crop(bbox)

    dw, dh = m_img.size
    scale_frac = float(np.clip(design_scale_pct, 10.0, 100.0)) / 100.0
    fit_ratio_mm = min(
        (box_u_span * scale_frac) / max(dw, 1),
        (box_v_span * scale_frac) / max(dh, 1),
    )
    target_w_mm = max(2.0, dw * fit_ratio_mm)
    target_h_mm = max(2.0, dh * fit_ratio_mm)

    cu_target = (box_u0 + box_u1) * 0.5 + float(offset_x_mm)
    cv_target = (box_v0 + box_v1) * 0.5 + float(offset_y_mm)

    # Focused high-res subgrid covering the placed design + 2 mm margin, clamped to template
    tpl_u0, tpl_u1 = u_min, u_min + W * step_mm
    tpl_v0, tpl_v1 = v_max - H * step_mm, v_max
    sub_u0 = max(tpl_u0, cu_target - target_w_mm * 0.5 - 2.0)
    sub_u1 = min(tpl_u1, cu_target + target_w_mm * 0.5 + 2.0)
    sub_v0 = max(tpl_v0, cv_target - target_h_mm * 0.5 - 2.0)
    sub_v1 = min(tpl_v1, cv_target + target_h_mm * 0.5 + 2.0)

    sub_span_max = max(sub_u1 - sub_u0, sub_v1 - sub_v0, 4.0)
    sub_step = float(np.clip(max(box_u_span, box_v_span) / 260.0, 0.18, 0.28))
    if sub_span_max / sub_step > 340.0:
        sub_step = sub_span_max / 340.0

    sub_W = max(16, int(np.ceil((sub_u1 - sub_u0) / sub_step)))
    sub_H = max(16, int(np.ceil((sub_v1 - sub_v0) / sub_step)))

    cu = sub_u0 + (np.arange(sub_W, dtype=np.float64) + 0.5) * sub_step
    cv = sub_v1 - (np.arange(sub_H, dtype=np.float64) + 0.5) * sub_step
    rf = np.clip((v_max - cv) / step_mm - 0.5, 0.0, float(H - 1))
    cf = np.clip((cu - u_min) / step_mm - 0.5, 0.0, float(W - 1))
    grid_rf, grid_cf = np.meshgrid(rf, cf, indexing="ij")

    sub_safe = (
        ndimage.map_coordinates(safe_mask.astype(np.float64), [grid_rf, grid_cf], order=0, mode="nearest")
        > 0.5
    )
    sub_w_front = ndimage.map_coordinates(w_front, [grid_rf, grid_cf], order=1, mode="nearest")
    sub_thick = ndimage.map_coordinates(thickness_mm, [grid_rf, grid_cf], order=1, mode="nearest")

    tw = max(4, int(round(target_w_mm / sub_step)))
    th = max(4, int(round(target_h_mm / sub_step)))
    m_res = np.asarray(m_img.resize((tw, th), Image.Resampling.BILINEAR)) > 127
    h_res = np.asarray(h_img.resize((tw, th), Image.Resampling.BILINEAR)).astype(np.float64) / 255.0

    center_r = (sub_v1 - cv_target) / sub_step
    center_c = (cu_target - sub_u0) / sub_step
    top_r = int(round(center_r - th / 2.0))
    left_c = int(round(center_c - tw / 2.0))

    canvas_mask = np.zeros((sub_H, sub_W), dtype=bool)
    canvas_height = np.zeros((sub_H, sub_W), dtype=np.float64)
    sr0 = max(0, -top_r)
    sc0 = max(0, -left_c)
    dr0 = max(0, top_r)
    dc0 = max(0, left_c)
    copy_h = min(th - sr0, sub_H - dr0)
    copy_w = min(tw - sc0, sub_W - dc0)

    if copy_h > 0 and copy_w > 0:
        canvas_mask[dr0 : dr0 + copy_h, dc0 : dc0 + copy_w] = m_res[
            sr0 : sr0 + copy_h, sc0 : sc0 + copy_w
        ]
        canvas_height[dr0 : dr0 + copy_h, dc0 : dc0 + copy_w] = h_res[
            sr0 : sr0 + copy_h, sc0 : sc0 + copy_w
        ]

    clipped_mask = canvas_mask & sub_safe
    if int(clipped_mask.sum()) < 16:
        raise ValueError(
            "Tasarım belirtilen ölçek/kaydırma ile kalıbın dolu güvenli yüzeyine denk gelmedi."
        )

    vy_s, vx_s = np.mgrid[0 : sub_H + 1, 0 : sub_W + 1]
    sub_u_edges = sub_u0 + vx_s.astype(np.float64) * sub_step
    sub_v_edges = sub_v1 - vy_s.astype(np.float64) * sub_step

    return {
        "u_edges": sub_u_edges,
        "v_edges": sub_v_edges,
        "w_front": sub_w_front,
        "thickness_mm": sub_thick,
        "mask": clipped_mask,
        "height": canvas_height,
        "sub_step_mm": sub_step,
    }


def _csg_bool(op: str, meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Run exact manifold3d boolean operation cleanly."""
    if op == "union":
        res = trimesh.boolean.union(meshes, engine="manifold")
    elif op == "difference":
        res = trimesh.boolean.difference(meshes, engine="manifold")
    elif op == "intersection":
        res = trimesh.boolean.intersection(meshes, engine="manifold")
    else:
        raise ValueError(f"Bilinmeyen CSG işlemi: {op}")

    if isinstance(res, trimesh.Scene):
        geoms = [
            g for g in res.dump(concatenate=False)
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        res = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]

    if not isinstance(res, trimesh.Trimesh) or len(res.faces) == 0:
        raise RuntimeError(f"CSG '{op}' sonucu boş geometri döndürdü.")
    return res


def _prepare_sculpture_design_mesh(
    design_image_path: str | Path | None,
    design_mesh_path: str | Path | None,
    sculpture_engine: str,
    quality_mode: str,
    cutout_dir: Path,
    progress_cb: Callable[[str, int, str], None] | None,
) -> tuple[trimesh.Trimesh, str]:
    """Load an uploaded 3D design mesh or reconstruct one via local TripoSG / Hunyuan3D AI."""
    if design_mesh_path and Path(design_mesh_path).exists():
        if progress_cb:
            progress_cb("design_mesh", 28, "3D tasarım dosyası yükleniyor...")
        return load_template_mesh(design_mesh_path), ""

    if not design_image_path or not Path(design_image_path).exists():
        raise FileNotFoundError("3D heykel/kabartma eklemek için bir fotoğraf veya 3D tasarım dosyası yükleyin.")

    if sculpture_engine == "triposg_pro":
        hier_depth = 9 if quality_mode == local_hunyuan3d.QUALITY_ULTRA else 8
        mesh, tele = local_triposg.generate_triposg_mesh(
            image_path=str(design_image_path),
            steps=35,
            hierarchical_depth=hier_depth,
            cutout_preview_dir=cutout_dir,
            progress_cb=progress_cb,
        )
    else:
        model_key = (
            local_hunyuan3d.MODEL_MINI_TURBO
            if sculpture_engine == "hunyuan2_mini"
            else local_hunyuan3d.MODEL_PRO_2_0
        )
        mesh, tele = local_hunyuan3d.generate_hunyuan3d_mesh(
            image_path=str(design_image_path),
            model_key=model_key,
            quality_mode=quality_mode,
            cutout_preview_dir=cutout_dir,
            progress_cb=progress_cb,
        )

    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    mesh = mesh.copy()
    mesh.apply_transform(rot)
    mesh = _clean_mesh(mesh)
    return mesh, tele.get("cutout_path", "")


def apply_design_to_template(
    template_path: str | Path,
    design_image_path: str | Path | None = None,
    design_mesh_path: str | Path | None = None,
    apply_mode: str = "inlay",
    surface_side: str = SURFACE_SIDE_AUTO,
    fit_mode: str = "smart_center",
    extract_mode: str = "auto",
    design_scale_pct: float = 68.0,
    depth_mm: float = 0.8,
    offset_x_mm: float = 0.0,
    offset_y_mm: float = 0.0,
    rotation_deg: float = 0.0,
    invert: bool = False,
    multipart_3mf: bool = True,
    sculpture_engine: str = "hunyuan2_pro",
    quality_mode: str = local_hunyuan3d.QUALITY_HIGH,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Apply a 2D image or 3D mesh design onto a 1:1 mm 3D template safely via conformal CSG."""
    t0 = time.perf_counter()
    if apply_mode not in APPLY_MODES:
        apply_mode = "inlay"

    if progress_cb:
        progress_cb("inspect", 12, "3D kalıp dosyası 1:1 mm ölçülerinde analiz ediliyor...")

    base_mesh = load_template_mesh(template_path)
    orig_dims = tuple(round(float(v), 2) for v in base_mesh.extents)

    detected_side, _ = detect_best_surface(base_mesh)
    used_side = detected_side if surface_side in (SURFACE_SIDE_AUTO, "", None) else surface_side
    if used_side not in SURFACE_SIDES:
        used_side = detected_side

    rot = _side_rotation_matrix(used_side)
    rot_inv = rot.T

    mesh_local = base_mesh.copy()
    mesh_local.apply_transform(rot)

    if progress_cb:
        progress_cb(
            "surface",
            22,
            f"Hedef yüzey ({SURFACE_SIDE_LABELS.get(used_side, used_side)}) ve kamera/delik boşlukları haritalanıyor...",
        )

    raster = _rasterize_surface_w(mesh_local, max_grid=240, edge_margin_mm=1.2)
    w_front = np.where(raster["surface_mask"], raster["w_front"], raster["w_outer_ref"])
    thickness_mm = raster["thickness_mm"]

    use_3d_sculpture = (apply_mode == "sculpture_3d") or (
        design_mesh_path is not None and str(design_mesh_path).strip() != ""
    )
    cutout_path = ""

    if not use_3d_sculpture:
        if not design_image_path or not Path(design_image_path).exists():
            raise FileNotFoundError("Lütfen kalıba uygulanacak bir tasarım fotoğrafı/logosu yükleyin.")

        if progress_cb:
            progress_cb("segment", 38, "Tasarım görselinin silueti ve derinlik haritası çıkarılıyor...")

        d_mask, d_height, is_logo, cutout_path = _extract_design_mask_and_height(
            design_image_path,
            extract_mode=extract_mode,
            invert=invert,
            apply_mode=apply_mode,
        )
        sub = _place_design_onto_subgrid(
            d_mask,
            d_height,
            raster,
            w_front,
            fit_mode=fit_mode,
            design_scale_pct=design_scale_pct,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
            rotation_deg=rotation_deg,
        )

        if progress_cb:
            progress_cb("build_solid", 58, "Tasarım kalıbın dış yüzey eğriliğine konformal olarak sarılıyor...")

        sub_w_front = sub["w_front"]
        sub_thick = sub["thickness_mm"]
        if apply_mode == "emboss":
            embed = np.minimum(0.45, np.maximum(0.20, sub_thick * 0.35))
            d_out = max(0.3, float(depth_mm))
            w_bot = sub_w_front - embed
            if is_logo:
                w_top = sub_w_front + d_out
            else:
                w_top = sub_w_front + d_out * (0.28 + 0.72 * sub["height"])
            design_local = _build_conformal_grid_mesh(
                sub["u_edges"], sub["v_edges"], w_bot, w_top, sub["mask"]
            )
        else:
            # Inlay / Engrave cutter: safe depth never punches through back wall
            req_depth = max(0.3, float(depth_mm))
            safe_cut = np.minimum(req_depth, np.maximum(0.35, sub_thick - 0.55))
            w_bot = sub_w_front - safe_cut
            w_top = sub_w_front + 1.4
            design_local = _build_conformal_grid_mesh(
                sub["u_edges"], sub["v_edges"], w_bot, w_top, sub["mask"]
            )

        design_world = design_local.copy()
        design_world.apply_transform(rot_inv)
    else:
        cutout_dir = Path(__file__).resolve().parent.parent / "input_images" / "cutouts"
        cutout_dir.mkdir(parents=True, exist_ok=True)
        sc_mesh, cutout_path = _prepare_sculpture_design_mesh(
            design_image_path=design_image_path,
            design_mesh_path=design_mesh_path,
            sculpture_engine=sculpture_engine,
            quality_mode=quality_mode,
            cutout_dir=cutout_dir,
            progress_cb=progress_cb,
        )

        if progress_cb:
            progress_cb("place_3d", 68, "3D tasarım kalıbın güvenli alanına oturtuluyor...")

        r0, r1, c0, c1 = _find_smart_placement_box(raster["safe_mask"], fit_mode)
        step_mm = float(raster["step_mm"])
        u_min, v_max = float(raster["u_min"]), float(raster["v_max"])
        box_u_span = max(4.0, (c1 - c0) * step_mm)
        box_v_span = max(4.0, (r1 - r0) * step_mm)

        scale_frac = float(np.clip(design_scale_pct, 10.0, 100.0)) / 100.0
        sc = sc_mesh.copy()
        sc_ext = sc.extents
        scale_xy = min(
            (box_u_span * scale_frac) / max(float(sc_ext[0]), 1e-4),
            (box_v_span * scale_frac) / max(float(sc_ext[1]), 1e-4),
        )
        sc.apply_scale(scale_xy)

        max_protrusion = max(2.0, float(depth_mm))
        if float(sc.extents[2]) > max_protrusion:
            z_ratio = max_protrusion / float(sc.extents[2])
            sc.apply_scale([1.0, 1.0, z_ratio])

        if abs(rotation_deg) > 0.1:
            rz = trimesh.transformations.rotation_matrix(
                np.deg2rad(float(rotation_deg)), [0.0, 0.0, 1.0]
            )
            sc.apply_transform(rz)

        sc_bounds = sc.bounds
        sc_cxy = (sc_bounds[0][:2] + sc_bounds[1][:2]) / 2.0
        target_u = u_min + ((c0 + c1) / 2.0) * step_mm + float(offset_x_mm)
        target_v = v_max - ((r0 + r1) / 2.0) * step_mm + float(offset_y_mm)

        rc_center = int(np.clip(round((r0 + r1) / 2.0), 0, raster["H"] - 1))
        cc_center = int(np.clip(round((c0 + c1) / 2.0), 0, raster["W"] - 1))
        surface_w_center = (
            float(w_front[rc_center, cc_center])
            if raster["surface_mask"][rc_center, cc_center]
            else float(raster["w_outer_ref"])
        )
        embed_d = 0.45 if apply_mode != "engrave" else min(float(depth_mm), 1.2)
        sc.apply_translation(
            [target_u - sc_cxy[0], target_v - sc_cxy[1], surface_w_center - embed_d - sc_bounds[0][2]]
        )

        # Clip 3D sculpture against safe_mask vertical prism so holes & edges remain untouched
        prism_bot = np.full_like(w_front, float(raster["w_min"]) - 5.0)
        prism_top = np.full_like(w_front, float(raster["w_max"]) + max_protrusion + 8.0)
        safe_prism_local = _build_conformal_grid_mesh(
            raster["u_edges"], raster["v_edges"], prism_bot, prism_top, raster["safe_mask"]
        )
        sc_clipped_local = _csg_bool("intersection", [sc, safe_prism_local])
        design_world = sc_clipped_local.copy()
        design_world.apply_transform(rot_inv)

    if progress_cb:
        progress_cb("csg", 80, "Manifold3D ile su sızdırmaz (watertight) katı model birleştiriliyor...")

    parts: list[dict[str, Any]] = []
    if apply_mode == "engrave":
        engraved = _csg_bool("difference", [base_mesh, design_world])
        parts = [{"name": "Kalip_Oymali", "mesh": engraved, "color_hex": "#2B313FFF"}]
        fused_mesh = engraved
    elif apply_mode == "inlay":
        design_inlay = _csg_bool("intersection", [base_mesh, design_world])
        base_pocket = _csg_bool("difference", [base_mesh, design_world])
        if multipart_3mf:
            parts = [
                {"name": "Kalip_Govde", "mesh": base_pocket, "color_hex": "#2B313FFF"},
                {"name": "Tasarim_Katmani", "mesh": design_inlay, "color_hex": "#F59E0BFF"},
            ]
        else:
            parts = [{"name": "Kalip_Govde", "mesh": base_pocket, "color_hex": "#2B313FFF"}]
        fused_mesh = base_pocket
    else:
        # emboss or sculpture_3d
        fused_mesh = _csg_bool("union", [base_mesh, design_world])
        if multipart_3mf:
            try:
                base_carved = _csg_bool("difference", [base_mesh, design_world])
            except Exception:
                base_carved = base_mesh
            parts = [
                {"name": "Kalip_Govde", "mesh": base_carved, "color_hex": "#2B313FFF"},
                {"name": "Tasarim_Katmani", "mesh": design_world, "color_hex": "#F59E0BFF"},
            ]
        else:
            parts = [{"name": "Kalip_Tasarimli", "mesh": fused_mesh, "color_hex": "#F59E0BFF"}]

    # Preserve relative registration and keep global min Z = 0.0
    global_min_z = min(float(p["mesh"].bounds[0][2]) for p in parts)
    if abs(global_min_z) > 1e-5:
        for p in parts:
            p["mesh"] = p["mesh"].copy()
            p["mesh"].apply_translation([0.0, 0.0, -global_min_z])
        fused_mesh = fused_mesh.copy()
        fused_mesh.apply_translation([0.0, 0.0, -float(fused_mesh.bounds[0][2])])

    glb_scene = trimesh.Scene()
    for p in parts:
        glb_scene.add_geometry(p["mesh"], node_name=p["name"], geom_name=p["name"])

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "parts": parts,
        "fused_mesh": fused_mesh,
        "glb_scene": glb_scene,
        "cutout_path": cutout_path,
        "detected_side": detected_side,
        "used_side": used_side,
        "used_side_label": SURFACE_SIDE_LABELS.get(used_side, used_side),
        "template_dims_mm": orig_dims,
        "telemetry": {
            "elapsed_sec": elapsed,
            "peak_vram_gb": 0.0,
            "device_name": "CSG Manifold3D + CPU",
            "apply_mode": apply_mode,
            "used_side": used_side,
            "part_count": len(parts),
        },
    }
