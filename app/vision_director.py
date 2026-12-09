"""AI Vision 3D Director & Pixel-Anchored Bambu Studio AMS Palette Planner."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from app import cloud_image_generators

VALID_ROLES = ("base_body", "mid_surface", "raised_detail", "recessed_cavity")
VALID_STYLES = ("volumetric_3d", "sculptural_relief")

ROLE_LABELS_TR: dict[str, str] = {
    "base_body": "Ana Gövde",
    "mid_surface": "Orta Yüzey",
    "raised_detail": "Kabartma Detay",
    "recessed_cavity": "İçe Oyuk",
}

_RELIEF_PROMPT_KEYWORDS = (
    "rölyef",
    "rolyef",
    "kabartma",
    "magnet",
    "anahtarlık",
    "anahtarlik",
    "plaka",
    "rozet",
    "arma",
    "logo",
    "tablo",
    "kale",
    "duvar",
    "bayrak",
    "siluet",
    "badge",
    "relief",
    "keychain",
    "kesit",
    "yarım",
    "yarim",
    "dilim",
    "soğan",
    "sogan",
    "domates",
    "enginar",
    "limon",
    "portakal",
    "kivi",
    "meyve",
    "sebze",
    "half",
    "slice",
    "cross",
)

_VOLUMETRIC_PROMPT_KEYWORDS = (
    "tam 3d",
    "heykel",
    "figür",
    "figur",
    "büst",
    "bust",
    "kupa",
    "vazo",
    "ejder",
    "havan",
    "oyuncak",
    "karakter",
)


@dataclass
class AmsColorSpec:
    """Single filament color slot in a Bambu Studio 4-color AMS palette."""

    slot: int
    name_tr: str
    hex: str
    role: str = "base_body"
    relief_offset_mm: float = 0.0
    is_outer_shell: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Vision3DPlan:
    """Structured 3D sculpting and multi-color AMS plan produced from a photo."""

    object_name_tr: str
    thinking_summary_tr: str
    recommended_style: str
    surface_detail_strength: float
    micro_texture: str
    ams_palette: list[dict[str, Any]] = field(default_factory=list)
    outer_shell_slot: int = 1
    used_ai_vision: bool = False
    provider: str = "Yerel LAB Analizi"
    ai_vision_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_hex(hex_str: str, fallback: str = "#D94F3D") -> str:
    """Normalize a hex color string to #RRGGBB uppercase."""
    raw = (hex_str or "").strip().upper()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) == 8:
        raw = raw[:6]
    if len(raw) == 3 and all(c in "0123456789ABCDEF" for c in raw):
        raw = "".join(c * 2 for c in raw)
    if len(raw) == 6 and all(c in "0123456789ABCDEF" for c in raw):
        return f"#{raw}"
    return fallback


def _hex_to_rgb(hex_str: str) -> np.ndarray:
    """Convert #RRGGBB string to uint8 RGB array of shape (3,)."""
    h = _normalize_hex(hex_str)
    return np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], dtype=np.uint8)


def _rgb_to_hex(rgb: np.ndarray | tuple[int, int, int]) -> str:
    """Convert RGB triplet to #RRGGBB uppercase string."""
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb[:3]]
    return f"#{r:02X}{g:02X}{b:02X}"


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert Nx3 uint8 RGB array to Nx3 float32 OpenCV CIE-LAB."""
    arr = np.asarray(rgb, dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return lab


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert Nx3 float32 OpenCV CIE-LAB array to Nx3 uint8 RGB."""
    arr = np.clip(np.asarray(lab, dtype=np.float32), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return rgb


def _turkish_color_name(rgb: np.ndarray | tuple[int, int, int]) -> str:
    """Map an RGB triplet to a concise, natural Turkish filament color name."""
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb[:3]]
    px = np.array([[[r, g, b]]], dtype=np.uint8)
    h, s, v = [int(x) for x in cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0]]
    # OpenCV Hue is [0, 179] -> degrees [0, 360)
    deg = h * 2.0

    if v < 42:
        return "Siyah"
    if s < 28:
        if v >= 220:
            return "Beyaz"
        if v >= 175:
            return "Krem"
        if v >= 110:
            return "Gri"
        return "Koyu Gri"
    if s < 65 and v >= 195 and 15 <= deg <= 55:
        return "Krem"

    if deg < 12 or deg >= 342:
        if v < 125 and s > 80:
            return "Bordo" if deg >= 330 else "Koyu Kırmızı"
        if s < 125 and v > 180:
            return "Lila Pembe"
        return "Kırmızı"
    if 12 <= deg < 34:
        if v < 130:
            return "Koyu Kahve"
        if s < 155 and v < 185:
            return "Kahverengi"
        if v > 205 and s < 95:
            return "Krem"
        return "Turuncu"
    if 34 <= deg < 62:
        if v > 210 and s < 105:
            return "Krem"
        if v < 135:
            return "Hardal"
        return "Sarı"
    if 62 <= deg < 155:
        if v < 115:
            return "Koyu Yeşil"
        if deg < 85 and s < 160:
            return "Zeytin Yeşili"
        if v > 185 and s < 130:
            return "Açık Yeşil"
        return "Yeşil"
    if 155 <= deg < 195:
        return "Turkuaz"
    if 195 <= deg < 250:
        if v < 120:
            return "Lacivert"
        return "Mavi"
    if 250 <= deg < 305:
        if v > 175 and s < 110:
            return "Lila"
        return "Mor"
    if v < 130:
        return "Bordo"
    if v > 175 and s < 120:
        return "Lila"
    return "Pembe"


def _extract_foreground_rgb(
    image_path: Path,
    cutout_rgba: Image.Image | None = None,
    max_dim: int = 256,
) -> tuple[np.ndarray, Image.Image]:
    """Extract foreground RGB pixels and a compact RGB thumbnail for vision analysis."""
    if cutout_rgba is not None:
        rgba = cutout_rgba.convert("RGBA")
        rgb_img = rgba.convert("RGB")
    else:
        with Image.open(image_path) as im:
            rgba = im.convert("RGBA")
            rgb_img = im.convert("RGB")

    # Resize thumbnail for fast local clustering and compact API upload
    w0, h0 = rgba.size
    scale = min(1.0, max_dim / float(max(w0, h0, 1)))
    nw = max(32, int(round(w0 * scale)))
    nh = max(32, int(round(h0 * scale)))
    rgba_s = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.asarray(rgba_s)
    alpha = arr[..., 3]
    rgb = arr[..., :3]

    if int((alpha < 200).sum()) > int(alpha.size * 0.05):
        # Ignore soft drop-shadow alpha fringes (< 210) so studio shadows don't steal an AMS color slot
        fg_mask = alpha > 210
        if int(fg_mask.sum()) < 64:
            fg_mask = alpha > 140
    else:
        # Estimate corner background color
        patch = max(4, min(nh, nw) // 20)
        corners = np.concatenate(
            [
                rgb[:patch, :patch].reshape(-1, 3),
                rgb[:patch, -patch:].reshape(-1, 3),
                rgb[-patch:, :patch].reshape(-1, 3),
                rgb[-patch:, -patch:].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(rgb.astype(np.float32) - bg.astype(np.float32), axis=-1)
        fg_mask = dist > 20.0
        fg_mask = ndimage.binary_fill_holes(fg_mask)
        # Filter soft neutral-gray studio drop shadows when object itself has chromatic colors
        if int(fg_mask.sum()) >= 64:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            fg_s = hsv[..., 1][fg_mask]
            if float((fg_s >= 45).mean()) > 0.30:
                non_shadow = ~((hsv[..., 1] < 25) & (hsv[..., 2] > 135))
                if int((fg_mask & non_shadow).sum()) >= 64:
                    fg_mask = fg_mask & non_shadow

    if int(fg_mask.sum()) < 64:
        fg_mask = np.ones((nh, nw), dtype=bool)

    fg_pixels = rgb[fg_mask]
    # Prepare clean 512px RGB preview for AI vision model
    v_scale = min(1.0, 512.0 / float(max(w0, h0, 1)))
    vw = max(64, int(round(w0 * v_scale)))
    vh = max(64, int(round(h0 * v_scale)))
    if rgba.mode == "RGBA" and int((np.asarray(rgba)[..., 3] < 200).sum()) > 100:
        bg_canvas = Image.new("RGBA", rgba.size, (240, 240, 240, 255))
        vision_rgb = Image.alpha_composite(bg_canvas, rgba).convert("RGB").resize((vw, vh), Image.Resampling.LANCZOS)
    else:
        vision_rgb = rgb_img.resize((vw, vh), Image.Resampling.LANCZOS)

    return fg_pixels, vision_rgb


def _infer_style_from_prompt_or_image(
    prompt_tr: str,
    rgb_img: Image.Image,
    filename_hint: str = "",
) -> str:
    """Heuristic fallback to pick sculptural_relief vs volumetric_3d without AI vision."""
    low_prompt = (prompt_tr or "").lower()
    low_all = f"{low_prompt} {(filename_hint or '').lower()}".strip()
    if any(k in low_prompt for k in _VOLUMETRIC_PROMPT_KEYWORDS):
        return "volumetric_3d"
    if any(k in low_all for k in _RELIEF_PROMPT_KEYWORDS):
        return "sculptural_relief"

    # Check if image looks like a flat icon/emblem/architectural front facade vs organic object
    arr = np.asarray(rgb_img.resize((128, 128), Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float((edges > 0).mean())
    if edge_density > 0.17:
        return "sculptural_relief"
    return "volumetric_3d"


def _ground_palette_to_image(
    fg_pixels: np.ndarray,
    seed_specs: list[dict[str, Any]],
    max_colors: int,
) -> list[dict[str, Any]]:
    """Anchor AI-proposed seed hex colors to actual foreground pixels in CIE-LAB."""
    if len(fg_pixels) == 0:
        return seed_specs[:max_colors]

    # Sample up to 12000 pixels for fast grounding
    if len(fg_pixels) > 12000:
        idx = np.linspace(0, len(fg_pixels) - 1, 12000, dtype=np.int64)
        sample_rgb = fg_pixels[idx]
    else:
        sample_rgb = fg_pixels

    sample_lab = _rgb_to_lab(sample_rgb)
    # Weight chroma lightly so dark/cream accents don't collapse into red/orange
    weights = np.array([1.0, 1.15, 1.15], dtype=np.float32)

    kept_specs: list[dict[str, Any]] = []
    seed_labs: list[np.ndarray] = []
    for sp in seed_specs[:max_colors]:
        rgb = _hex_to_rgb(str(sp.get("hex", "#D94F3D")))
        lab = _rgb_to_lab(rgb[None, :])[0]
        seed_labs.append(lab)
        kept_specs.append(dict(sp))

    if not kept_specs:
        return []

    seed_mat = np.vstack(seed_labs)  # (K, 3)
    dists = np.linalg.norm((sample_lab[:, None, :] - seed_mat[None, :, :]) * weights, axis=-1)
    assign = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(len(sample_lab)), assign]

    min_count = max(12, int(len(sample_lab) * 0.004))
    refined_labs: list[np.ndarray] = []
    valid_specs: list[dict[str, Any]] = []

    for k, sp in enumerate(kept_specs):
        mask = assign == k
        count = int(mask.sum())
        if count < min_count:
            # Keep if it was explicitly marked outer shell or a small focal detail close to at least a few pixels
            if sp.get("is_outer_shell") or int((dists[:, k] < 38.0).sum()) >= 8:
                refined_labs.append(seed_labs[k])
                valid_specs.append(sp)
            continue

        cluster_median = np.median(sample_lab[mask], axis=0)
        # Blend AI semantic intent (35%) with actual pixel median (65%)
        blended = 0.35 * seed_labs[k] + 0.65 * cluster_median

        # Prevent duplicate/collapsed centroids (< 10 LAB units apart)
        too_close = any(float(np.linalg.norm(blended - prev)) < 10.0 for prev in refined_labs)
        if too_close:
            continue

        refined_labs.append(blended)
        sp_copy = dict(sp)
        rgb_refined = _lab_to_rgb(blended[None, :])[0]
        sp_copy["hex"] = _rgb_to_hex(rgb_refined)
        if not sp_copy.get("name_tr"):
            sp_copy["name_tr"] = _turkish_color_name(rgb_refined)
        valid_specs.append(sp_copy)

    # Respect AI Vision's deliberate color count (e.g. 2 colors for a smooth pot), only filling dropped duplicates
    target_k = min(max_colors, len(kept_specs))
    while len(valid_specs) < target_k and len(refined_labs) > 0:
        cur_mat = np.vstack(refined_labs)
        cur_d = np.min(np.linalg.norm((sample_lab[:, None, :] - cur_mat[None, :, :]) * weights, axis=-1), axis=1)
        far_mask = cur_d > 24.0
        if int(far_mask.sum()) < max(20, int(len(sample_lab) * 0.01)):
            break
        far_lab = np.median(sample_lab[cur_d >= np.percentile(cur_d, 90)], axis=0)
        rgb_far = _lab_to_rgb(far_lab[None, :])[0]
        role = "recessed_cavity" if far_lab[0] < 85.0 else "raised_detail"
        offset = -1.2 if role == "recessed_cavity" else 0.7
        refined_labs.append(far_lab)
        valid_specs.append(
            {
                "slot": len(valid_specs) + 1,
                "name_tr": _turkish_color_name(rgb_far),
                "hex": _rgb_to_hex(rgb_far),
                "role": role,
                "relief_offset_mm": offset,
                "is_outer_shell": False,
            }
        )

    # Re-index slots cleanly 1..N while ensuring Slot 1 is base_body (or largest cluster)
    for idx, sp in enumerate(valid_specs):
        sp["slot"] = idx + 1
        role = str(sp.get("role") or "mid_surface")
        if role not in VALID_ROLES:
            role = "mid_surface"
        sp["role"] = role
        try:
            off = float(sp.get("relief_offset_mm", 0.0))
        except (TypeError, ValueError):
            off = 0.0
        sp["relief_offset_mm"] = round(float(np.clip(off, -2.0, 1.5)), 2)
        sp["is_outer_shell"] = bool(sp.get("is_outer_shell", False))

    if valid_specs and not any(sp["is_outer_shell"] for sp in valid_specs):
        valid_specs[0]["is_outer_shell"] = True

    return valid_specs[:max_colors]


def _consolidate_shading_clusters(
    centers_lab: np.ndarray,
    counts: np.ndarray,
    is_smooth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge clusters that are only lighting shades or specular highlights of the same material."""
    labs = [np.asarray(c, dtype=np.float32) for c in centers_lab]
    cnts = [int(x) for x in counts]
    total_cnt = max(sum(cnts), 1)

    while len(labs) > 2:
        merged = False
        n = len(labs)
        best_pair: tuple[int, int] | None = None
        best_score = 1e9
        for i in range(n):
            for j in range(i + 1, n):
                li, ai, bi = labs[i]
                lj, aj, bj = labs[j]
                ci = float(np.hypot(ai - 128.0, bi - 128.0))
                cj = float(np.hypot(aj - 128.0, bj - 128.0))
                dl = abs(float(li - lj))
                dab = float(np.hypot(ai - aj, bi - bj))

                same_material = False
                if not is_smooth:
                    # Preserve rich tonal zones on textured objects & reliefs; merge only true duplicates
                    if dab < 7.0 and dl < 16.0:
                        same_material = True
                elif ci >= 16.0 and cj >= 16.0:
                    ang_i = float(np.arctan2(bi - 128.0, ai - 128.0))
                    ang_j = float(np.arctan2(bj - 128.0, aj - 128.0))
                    ang_diff_deg = float(np.rad2deg(abs((ang_i - ang_j + np.pi) % (2.0 * np.pi) - np.pi)))
                    if dab < 18.0 and ang_diff_deg < 22.0 and dl < 55.0:
                        same_material = True
                    elif ang_diff_deg < 18.0 and min(cnts[i], cnts[j]) < 0.18 * total_cnt and dl < 70.0:
                        same_material = True
                elif ci < 16.0 and cj < 16.0 and dl < 35.0:
                    same_material = True

                if same_material:
                    score = dab + 0.35 * dl
                    if score < best_score:
                        best_score = score
                        best_pair = (i, j)

        if best_pair is not None:
            i, j = best_pair
            ci, cj = cnts[i], cnts[j]
            tot = max(ci + cj, 1)
            new_lab = (labs[i] * ci + labs[j] * cj) / float(tot)
            labs[i] = new_lab
            cnts[i] = tot
            labs.pop(j)
            cnts.pop(j)
            merged = True
        if not merged:
            break

    return np.vstack(labs), np.asarray(cnts, dtype=np.int64)


def _is_smooth_volumetric_object(vision_rgb: Image.Image) -> bool:
    """Detect smooth industrial objects (pots, cups, smooth toys) that should not get bumpy relief."""
    arr = np.asarray(vision_rgb.resize((160, 160), Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # Ignore outer studio boundary edges by checking interior edge density
    edges = cv2.Canny(gray, 90, 200)
    interior = edges[12:-12, 12:-12]
    return float((interior > 0).mean()) < 0.06


def _analyze_local_palette(
    fg_pixels: np.ndarray,
    vision_rgb: Image.Image,
    prompt_tr: str,
    max_colors: int = 4,
    filename_hint: str = "",
    ai_vision_error: str = "",
) -> Vision3DPlan:
    """Zero-API deterministic CIE-LAB K-means + semantic role inference fallback."""
    k = max(2, min(4, int(max_colors)))
    if len(fg_pixels) > 12000:
        idx = np.linspace(0, len(fg_pixels) - 1, 12000, dtype=np.int64)
        sample_rgb = fg_pixels[idx]
    else:
        sample_rgb = fg_pixels

    if len(sample_rgb) < k * 4:
        sample_rgb = np.vstack([sample_rgb, np.array([[200, 70, 60], [235, 220, 185], [90, 45, 35], [50, 90, 45]], dtype=np.uint8)])

    sample_lab = _rgb_to_lab(sample_rgb)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers_lab = cv2.kmeans(
        sample_lab,
        k,
        None,
        criteria,
        4,
        cv2.KMEANS_PP_CENTERS,
    )
    style = _infer_style_from_prompt_or_image(prompt_tr, vision_rgb, filename_hint=filename_hint)
    smooth_vol = style == "volumetric_3d" and _is_smooth_volumetric_object(vision_rgb)

    labels = labels.ravel()
    counts = np.bincount(labels, minlength=k)
    centers_lab, counts = _consolidate_shading_clusters(centers_lab, counts, is_smooth=smooth_vol)
    order = np.argsort(-counts)  # Largest cluster first

    centers_rgb = _lab_to_rgb(centers_lab)

    # Identify semantic roles from relative luminance and saturation
    lums = centers_lab[:, 0]
    chromas = np.hypot(centers_lab[:, 1] - 128.0, centers_lab[:, 2] - 128.0)
    darkest_idx = int(np.argmin(lums))
    brightest_idx = int(np.argmax(lums))

    palette: list[dict[str, Any]] = []
    for slot_idx, c_idx in enumerate(order):
        rgb = centers_rgb[c_idx]
        hex_code = _rgb_to_hex(rgb)
        name_tr = _turkish_color_name(rgb)
        is_dominant = slot_idx == 0

        if is_dominant:
            role = "base_body"
            offset = 0.0
        elif c_idx == darkest_idx and lums[c_idx] < lums[order[0]] - 15.0:
            role = "recessed_cavity"
            offset = -1.3
        elif c_idx == brightest_idx and lums[c_idx] > lums[order[0]] + 12.0:
            role = "raised_detail"
            offset = 0.75
        elif chromas[c_idx] > chromas[order[0]] + 12.0:
            role = "raised_detail"
            offset = 0.55
        else:
            role = "mid_surface"
            offset = 0.25

        palette.append(
            AmsColorSpec(
                slot=slot_idx + 1,
                name_tr=name_tr,
                hex=hex_code,
                role=role,
                relief_offset_mm=offset,
                is_outer_shell=is_dominant,
            ).to_dict()
        )

    detail_strength = 0.0 if smooth_vol else 0.78
    micro_tex = "pürüzsüz endüstriyel yüzey" if smooth_vol else "organik yüzey dokusu"

    style_desc = "çok renkli 3D katmanlı rölyef" if style == "sculptural_relief" else "tam 3D hacimli çok renkli model"
    obj_name = (prompt_tr or "Yüklenen Nesne").strip()[:48] or "Yüklenen Nesne"
    color_names = ", ".join(p["name_tr"] for p in palette)
    thinking = (
        f"Görsel yerel CIE-LAB renk ve ton analiziyle incelendi; baskın yapı {palette[0]['name_tr']} "
        f"ana gövde olarak belirlenip {style_desc} planlandı. "
        + (
            f"Pürüzsüz yüzey formu korunarak {len(palette)} renkli Bambu AMS paleti ({color_names}) oluşturuldu."
            if smooth_vol
            else f"Koyu çukur bölgeler içe oyulup açık/parlak detaylar kabartma yapılarak {len(palette)} renkli Bambu AMS paleti ({color_names}) oluşturuldu."
        )
    )

    return Vision3DPlan(
        object_name_tr=obj_name,
        thinking_summary_tr=thinking,
        recommended_style=style,
        surface_detail_strength=detail_strength,
        micro_texture=micro_tex,
        ams_palette=palette,
        outer_shell_slot=1,
        used_ai_vision=False,
        provider="Yerel LAB Analizi",
        ai_vision_error=ai_vision_error,
    )


def _build_vision_prompt(prompt_tr: str, max_colors: int) -> str:
    """Build strict JSON instruction for Gemini / OpenAI multimodal 3D planning."""
    user_hint = (prompt_tr or "").strip()
    hint_line = f'Kullanıcının notu: "{user_hint}"\n' if user_hint else ""
    return (
        "Sen kıdemli bir 3D Heykeltıraş ve Bambu Studio AMS 3D Baskı Başmühendisisin.\n"
        f"{hint_line}"
        "Sana verilen fotoğraftaki nesneyi dikkatlice incele ve bunu gerçekçi, kusursuz, çok renkli bir "
        "3D baskı modeline dönüştürmek için mühendislik planı çıkar.\n\n"
        "KURALLAR:\n"
        "1. Nesnenin ne olduğunu net tanımla (ör. 'Yarım Kesilmiş Domates', 'Türk Bayraklı Kale', 'Ejder Meyvesi').\n"
        "2. 'thinking_summary_tr' alanında 2-3 cümleyle Türkçe düşünme sürecini yaz: nesne nedir, hangi kısımları "
        "içe oyulmalı (ör. domates çekirdek yuvaları, kale pencereleri, oyuklar), hangi kısımları dışa kabartılmalı "
        "(ör. çekirdekler, taş dokusu, çiçek/ağaç, bayrak) ve arka/görünmeyen dış yüzey hangi renkte olmalı.\n"
        "3. 'recommended_style':\n"
        "   - 'sculptural_relief': Düz arka yüzeyli magnet, duvar plakası, logo, arma, kale/manzara VE "
        "kesilmiş/yarım meyve-sebze kesitleri (ör. yarım soğan kesiti, domates kesiti, enginar kesiti, dilim meyve) "
        "— çünkü kesitlerde siluetin bozulmadan korunması ve iç halkaların/çekirdeklerin net 4 renk kabartılması gerekir.\n"
        "   - 'volumetric_3d': Tam 360° hacimli figür, oyuncak, kupa, büst, vazo, bütün obje.\n"
        f"4. 'ams_palette': Fotoğrafta doğrudan görünen en önemli gerçek mat PLA renklerini seç (en fazla {max_colors} adet, 2 ile {max_colors} arası).\n"
        "   - Eğer nesne gerçekte sadece 2 veya 3 ana renkten oluşuyorsa (ör. dışı kırmızı içi siyah tencere), ışık gölgelerini ayrı filament rengi olarak bölme — sadece gerçek 2-3 ana rengi döndür!\n"
        "   - Pürüzsüz endüstriyel objelerde (tencere, kupa, pürüzsüz oyuncak) 'surface_detail_strength' değerini 0.0 ile 0.15 arasında tut; sadece oyulması gereken kesit/kabartma/taş/çekirdek dokularında 0.65–0.95 ver.\n"
        "   - Slot 1 ana/baskın gövde rengi olsun. Eğer nesne kesit/meyve/3D obje ise görünmeyen dış/arka kabuğa ait "
        "renge mutlaka `is_outer_shell: true` ver (ör. kesilmiş domateste dış kırmızı kabuk, tencerede dış kırmızı gövde `is_outer_shell: true` olmalı!).\n"
        "   - Her renge fiziksel kabartma rolü ve mm cinsinden yüzey derinlik farkı (`relief_offset_mm`, -2.0 ile +1.5 arası) ata:\n"
        "     * Koyu delik / pencere / jel çekirdek yuvası -> role: 'recessed_cavity', relief_offset_mm: -1.2 ile -1.8\n"
        "     * Küçük çekirdek / çiçek / taş detayı / aksesuar -> role: 'raised_detail', relief_offset_mm: +0.6 ile +1.2\n"
        "     * Ana gövde / duvar / etli kısım -> role: 'base_body' veya 'mid_surface', relief_offset_mm: 0.0 ile +0.5\n\n"
        "SADECE geçerli bir JSON objesi döndür (markdown çiti yok):\n"
        "{\n"
        '  "object_name_tr": "Kısa Türkçe nesne adı",\n'
        '  "thinking_summary_tr": "2-3 cümlelik Türkçe 3D heykel & AMS renk planı",\n'
        '  "recommended_style": "volumetric_3d veya sculptural_relief",\n'
        '  "surface_detail_strength": 0.8,\n'
        '  "micro_texture": "kısa doku tarifi",\n'
        '  "ams_palette": [\n'
        '    {"slot": 1, "name_tr": "Kırmızı Kabuk", "hex": "#C82820", "role": "base_body", "relief_offset_mm": 0.0, "is_outer_shell": true}\n'
        "  ]\n"
        "}"
    )


def _parse_ai_vision_json(
    raw_text: str,
    fg_pixels: np.ndarray,
    vision_rgb: Image.Image,
    prompt_tr: str,
    max_colors: int,
    provider_label: str,
    filename_hint: str = "",
) -> Vision3DPlan:
    """Parse AI vision JSON, normalize fields, and anchor hex palette to foreground pixels."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("AI Vision geçerli JSON döndürmedi.")
        data = json.loads(match.group(0))

    raw_pal = data.get("ams_palette") or []
    if not isinstance(raw_pal, list) or len(raw_pal) < 2:
        raise ValueError("AI Vision en az 2 AMS rengi döndürmedi.")

    norm_seeds: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_pal[:max_colors]):
        if not isinstance(item, dict):
            continue
        hex_code = _normalize_hex(str(item.get("hex", "")))
        rgb = _hex_to_rgb(hex_code)
        name_tr = str(item.get("name_tr") or "").strip() or _turkish_color_name(rgb)
        role = str(item.get("role") or "mid_surface").strip()
        if role not in VALID_ROLES:
            role = "base_body" if idx == 0 else "mid_surface"
        try:
            offset = float(item.get("relief_offset_mm", 0.0))
        except (TypeError, ValueError):
            offset = 0.0
        norm_seeds.append(
            {
                "slot": idx + 1,
                "name_tr": name_tr,
                "hex": hex_code,
                "role": role,
                "relief_offset_mm": float(np.clip(offset, -2.0, 1.5)),
                "is_outer_shell": bool(item.get("is_outer_shell", idx == 0)),
            }
        )

    grounded = _ground_palette_to_image(fg_pixels, norm_seeds, max_colors=max_colors)
    if len(grounded) < 2:
        raise ValueError("Renkler görsel pikselleriyle eşleştirilemedi.")

    outer_slot = 1
    for sp in grounded:
        if sp.get("is_outer_shell"):
            outer_slot = int(sp["slot"])
            break

    style = str(data.get("recommended_style") or "").strip()
    if style not in VALID_STYLES:
        style = _infer_style_from_prompt_or_image(prompt_tr, vision_rgb, filename_hint=filename_hint)

    try:
        strength = float(data.get("surface_detail_strength", 0.8))
    except (TypeError, ValueError):
        strength = 0.8
    strength = round(float(np.clip(strength, 0.2, 1.0)), 2)

    obj_name = str(data.get("object_name_tr") or "").strip() or (prompt_tr or "3D Model").strip()[:48]
    thinking = str(data.get("thinking_summary_tr") or "").strip()
    if not thinking:
        thinking = f"{obj_name} için yüzey detayları ve {len(grounded)} renkli Bambu AMS planı hazırlandı."

    return Vision3DPlan(
        object_name_tr=obj_name,
        thinking_summary_tr=thinking,
        recommended_style=style,
        surface_detail_strength=strength,
        micro_texture=str(data.get("micro_texture") or "pürüzsüz mat yüzey").strip(),
        ams_palette=grounded,
        outer_shell_slot=outer_slot,
        used_ai_vision=True,
        provider=provider_label,
    )


def analyze_image_for_3d(
    image_path: str | Path,
    prompt_tr: str = "",
    max_colors: int = 4,
    use_ai_vision: bool = True,
    cutout_rgba: Image.Image | None = None,
) -> Vision3DPlan:
    """Analyze a photo with Gemini/OpenAI Vision (or local LAB fallback) to plan 3D sculpting & AMS colors."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Analiz edilecek görsel bulunamadı: {path}")

    k = max(2, min(4, int(max_colors)))
    fg_pixels, vision_rgb = _extract_foreground_rgb(path, cutout_rgba=cutout_rgba)

    last_err = ""
    if use_ai_vision:
        settings = cloud_image_generators.load_settings()
        gemini_key = settings.get("GEMINI_API_KEY", "").strip()
        openai_key = settings.get("OPENAI_API_KEY", "").strip()
        prompt_text = _build_vision_prompt(prompt_tr=prompt_tr, max_colors=k)

        if gemini_key:
            from google import genai
            from google.genai import types

            client = cloud_image_generators.create_gemini_client(gemini_key, timeout_ms=30000)
            for model_name in getattr(
                cloud_image_generators,
                "GEMINI_TEXT_FALLBACKS",
                (cloud_image_generators.GEMINI_TEXT_MODEL,),
            ):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[vision_rgb, prompt_text],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.2,
                        ),
                    )
                    return _parse_ai_vision_json(
                        getattr(resp, "text", "") or "",
                        fg_pixels=fg_pixels,
                        vision_rgb=vision_rgb,
                        prompt_tr=prompt_tr,
                        max_colors=k,
                        provider_label=f"Google Gemini Vision ({model_name})",
                        filename_hint=path.stem,
                    )
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"

        if openai_key:
            try:
                from openai import OpenAI

                buf = io.BytesIO()
                vision_rgb.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                client = OpenAI(api_key=openai_key, timeout=10.0)
                resp = client.chat.completions.create(
                    model=cloud_image_generators.OPENAI_TEXT_MODEL,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                )
                raw = resp.choices[0].message.content or ""
                return _parse_ai_vision_json(
                    raw,
                    fg_pixels=fg_pixels,
                    vision_rgb=vision_rgb,
                    prompt_tr=prompt_tr,
                    max_colors=k,
                    provider_label="OpenAI Vision",
                    filename_hint=path.stem,
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"

    return _analyze_local_palette(
        fg_pixels=fg_pixels,
        vision_rgb=vision_rgb,
        prompt_tr=prompt_tr,
        max_colors=k,
        filename_hint=path.stem,
        ai_vision_error=last_err,
    )
