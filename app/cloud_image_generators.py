"""Dual-engine Cloud Image Generation (OpenAI & Google Gemini) for 3D Studio."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv, set_key
from google import genai
from google.genai import types
from openai import OpenAI
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
INPUT_IMAGES_DIR = PROJECT_ROOT / "input_images"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "docs" / "AI_CONCEPT_SYSTEM_PROMPT.md"
DOCS_GUIDE_PATH = PROJECT_ROOT / "docs" / "API_SETUP_GUIDE.md"

INPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
OPENAI_TEXT_MODEL = "gpt-4.1-mini"
OPENAI_IMAGE_MODELS = ("gpt-image-2.5-sunburst", "gpt-image-2.5-flare")
GEMINI_TEXT_MODEL = "gemini-3.5-flash"
GEMINI_TEXT_FALLBACKS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")
GEMINI_IMAGE_MODELS = ("gemini-nano-banana-2.1", "gemini-3-pro-image")


@dataclass
class ConceptGenerationResult:
    """Structured result returned after generating a 3D-ready 2D concept image."""

    image_path: str
    english_prompt: str
    provider: str
    model_used: str
    palette: list[dict[str, str]] = field(default_factory=list)
    background_hex: str = "#808080"
    archetype: str = "Volumetric 3D"
    slicer_note_tr: str = ""
    palette_markdown: str = ""


def load_system_prompt() -> str:
    """Load the strict 3D concept system instruction from docs/AI_CONCEPT_SYSTEM_PROMPT.md."""
    if not SYSTEM_PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"Sistem talimatı dosyası bulunamadı: {SYSTEM_PROMPT_PATH}"
        )
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def load_settings() -> dict[str, str]:
    """Load API keys and studio settings from the local .env file and environment."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)
    return {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", "").strip(),
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", "").strip(),
        "COMFYUI_URL": (os.getenv("COMFYUI_URL", DEFAULT_COMFYUI_URL) or DEFAULT_COMFYUI_URL).strip(),
    }


def save_settings(openai_key: str, gemini_key: str, comfyui_url: str) -> dict[str, str]:
    """Persist API keys and ComfyUI URL to the local .env file safely."""
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")

    clean_openai = (openai_key or "").strip()
    clean_gemini = (gemini_key or "").strip()
    clean_comfy = (comfyui_url or DEFAULT_COMFYUI_URL).strip().rstrip("/")

    set_key(str(ENV_PATH), "OPENAI_API_KEY", clean_openai)
    set_key(str(ENV_PATH), "GEMINI_API_KEY", clean_gemini)
    set_key(str(ENV_PATH), "COMFYUI_URL", clean_comfy)

    os.environ["OPENAI_API_KEY"] = clean_openai
    os.environ["GEMINI_API_KEY"] = clean_gemini
    os.environ["COMFYUI_URL"] = clean_comfy

    return load_settings()


def _format_api_error(provider: str, exc: Exception) -> str:
    """Translate raw API SDK exceptions into actionable Turkish diagnostics."""
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "invalid_api_key" in low or "api_key_invalid" in low or "unauthorized" in low:
        return f"{provider} kimlik doğrulama hatası (401): API anahtarı geçersiz veya eksik. Ayarlar sekmesinden kontrol edin."
    if "403" in low or "permission" in low or "forbidden" in low:
        return f"{provider} erişim izni hatası (403): Hesap veya proje bu modele yetkili değil ({msg})."
    if "404" in low or "not_found" in low or "does not exist" in low:
        return f"{provider} model bulunamadı hatası (404): Seçili model hesabınızda etkin olmayabilir ({msg})."
    if "429" in low or "rate" in low or "quota" in low or "insufficient_quota" in low:
        return f"{provider} kota/limit hatası (429): Bakiye yetersiz veya istek limiti aşıldı ({msg})."
    if "connection" in low or "timeout" in low or "timed out" in low:
        return f"{provider} ağ/zaman aşımı hatası: İnternet bağlantısını kontrol edin ({msg})."
    return f"{provider} API hatası: {msg}"


def test_openai_connection(api_key: str) -> tuple[bool, str]:
    """Verify OpenAI API connectivity by listing models."""
    key = (api_key or "").strip()
    if not key:
        return False, "OpenAI API anahtarı girilmedi."
    try:
        client = OpenAI(api_key=key)
        models = client.models.list()
        count = len(getattr(models, "data", []) or [])
        return True, f"OpenAI bağlantısı başarılı ({count} erişilebilir model doğrulandı)."
    except Exception as exc:
        return False, _format_api_error("OpenAI", exc)


def create_gemini_client(api_key: str, timeout_ms: int | None = None) -> genai.Client:
    """Create a google-genai Client with safe minimum deadline (>=30s when specified)."""
    key = (api_key or "").strip()
    safe_ms = max(30000, int(timeout_ms)) if timeout_ms else None
    http_opts = types.HttpOptions(timeout=safe_ms) if safe_ms else None
    return genai.Client(api_key=key, http_options=http_opts)


def test_gemini_connection(api_key: str) -> tuple[bool, str]:
    """Verify Google Gemini API connectivity using google-genai SDK."""
    key = (api_key or "").strip()
    if not key:
        return False, "Google Gemini API anahtarı girilmedi."
    try:
        client = create_gemini_client(key, timeout_ms=30000)
        models = list(client.models.list(config={"page_size": 5}))
        return True, f"Google Gemini bağlantısı başarılı ({len(models)} model örneği doğrulandı)."
    except Exception as exc:
        return False, _format_api_error("Google Gemini", exc)


def _slugify(text: str, max_len: int = 32) -> str:
    """Create a filesystem-safe ASCII slug from Turkish user input."""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    ascii_text = text.translate(tr_map).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    return (slug[:max_len] or "concept").strip("_")


def _parse_concept_spec(raw_text: str, fallback_idea: str) -> dict[str, Any]:
    """Parse JSON returned by the prompt optimizer LLM and normalize required fields."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("Prompt optimizasyon modeli geçerli JSON döndürmedi.")
        data = json.loads(match.group(0))

    english_prompt = str(data.get("english_prompt", "")).strip()
    if not english_prompt:
        english_prompt = (
            f"Single isolated 3D printable solid miniature sculpture of {fallback_idea}, "
            "smooth matte vinyl toy and solid matte PLA aesthetic, chunky watertight manifold geometry, "
            "maximum 45-degree overhangs with chamfered undercuts, integrated flat Z=0 bevelled base, "
            "strictly 4 solid flat matte color zones separated by crisp recessed panel lines, "
            "3/4 isometric view with 90mm telephoto lens simulation, 1:1 full-shot centered with 18% empty margin, "
            "infinite focus, completely flat shadowless albedo-dominant studio lighting, "
            "solid uniform #808080 neutral gray background, zero cast shadow, zero contact shadow, "
            "no gradients, no glossy reflections, no floating parts, no text, no multiple views."
        )

    bg_hex = str(data.get("background_hex", "#808080")).strip().upper()
    if bg_hex not in ("#808080", "#FFFFFF"):
        bg_hex = "#808080"

    archetype = str(data.get("archetype", "Volumetric 3D")).strip() or "Volumetric 3D"
    slicer_note_tr = str(data.get("slicer_note_tr", "")).strip() or (
        "Model Z=0 taban düzlemine tam oturacak şekilde konumlandırılmalı ve 45° altı çıkıntılar kontrol edilmelidir. "
        "Bambu Studio / OrcaSlicer içinde Smart Fill kenar algılama ile 4 mat renk slotunu panel hatlarından tek tıkla boyayın."
    )

    raw_palette = data.get("palette") or []
    palette: list[dict[str, str]] = []
    for idx in range(4):
        item = raw_palette[idx] if idx < len(raw_palette) and isinstance(raw_palette[idx], dict) else {}
        palette.append(
            {
                "slot": str(item.get("slot") or f"Slot {idx + 1}"),
                "name": str(item.get("name") or f"Matte PLA {idx + 1}"),
                "hex": str(item.get("hex") or ["#2E4057", "#F2A900", "#E8ECEF", "#D94F3D"][idx]),
                "region": str(item.get("region") or "Bölge belirtilmedi"),
                "seam": str(item.get("seam") or "Keskin V-kanal panel hattı"),
            }
        )

    return {
        "archetype": archetype,
        "background_hex": bg_hex,
        "english_prompt": english_prompt,
        "palette": palette,
        "slicer_note_tr": slicer_note_tr,
    }


def _format_palette_markdown(palette: list[dict[str, str]], background_hex: str, archetype: str) -> str:
    """Format the 4-color AMS filament map as a clean Markdown table."""
    lines = [
        f"**Geometri Tipi:** `{archetype}` | **Arka Plan:** `{background_hex}`",
        "",
        "| AMS Slotu | Filament Rengi (Mat PLA) | HEX | Geometri Bölgeleri | Smart Fill Sınır Tekniği |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in palette:
        lines.append(
            f"| {row['slot']} | {row['name']} | `{row['hex']}` | {row['region']} | {row['seam']} |"
        )
    return "\n".join(lines)


def _save_normalized_png(image_bytes: bytes, prefix: str, idea: str) -> str:
    """Normalize generated image bytes to a 1024x1024 RGB PNG under input_images/."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")

        if rgb.size != (1024, 1024):
            rgb = rgb.resize((1024, 1024), Image.Resampling.LANCZOS)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{_slugify(idea)}_{timestamp}.png"
        out_path = INPUT_IMAGES_DIR / filename
        rgb.save(out_path, format="PNG", optimize=True)
        return str(out_path)


def _build_result(
    image_path: str,
    spec: dict[str, Any],
    provider: str,
    model_used: str,
) -> ConceptGenerationResult:
    """Assemble ConceptGenerationResult from parsed spec and saved image path."""
    palette_md = _format_palette_markdown(
        spec["palette"], spec["background_hex"], spec["archetype"]
    )
    return ConceptGenerationResult(
        image_path=image_path,
        english_prompt=spec["english_prompt"],
        provider=provider,
        model_used=model_used,
        palette=spec["palette"],
        background_hex=spec["background_hex"],
        archetype=spec["archetype"],
        slicer_note_tr=spec["slicer_note_tr"],
        palette_markdown=palette_md,
    )


def generate_concept_openai(
    turkish_idea: str,
    image_model: str = "gpt-image-2.5-sunburst",
    api_key: str | None = None,
) -> ConceptGenerationResult:
    """Optimize a Turkish 3D idea via gpt-4.1-mini and render a 1024x1024 PNG via GPT Image 2.5."""
    idea = (turkish_idea or "").strip()
    if not idea:
        raise ValueError("Lütfen önce Türkçe bir 3D model fikri yazın.")

    settings = load_settings()
    key = (api_key or settings.get("OPENAI_API_KEY", "")).strip()
    if not key:
        raise ValueError("OPENAI_API_KEY tanımlı değil. '⚙️ API Anahtarları ve Ayarlar' sekmesinden ekleyin.")

    selected_model = image_model if image_model in OPENAI_IMAGE_MODELS else OPENAI_IMAGE_MODELS[0]
    system_prompt = load_system_prompt()
    client = OpenAI(api_key=key)

    try:
        chat_resp = client.chat.completions.create(
            model=OPENAI_TEXT_MODEL,
            response_format={"type": "json_object"},
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": idea},
            ],
        )
        raw_spec = chat_resp.choices[0].message.content or ""
        spec = _parse_concept_spec(raw_spec, idea)

        img_resp = client.images.generate(
            model=selected_model,
            prompt=spec["english_prompt"],
            size="1024x1024",
            quality="high",
            output_format="png",
        )
        first_item = img_resp.data[0]
        if getattr(first_item, "b64_json", None):
            img_bytes = base64.b64decode(first_item.b64_json)
        elif getattr(first_item, "url", None):
            dl = requests.get(first_item.url, timeout=60)
            dl.raise_for_status()
            img_bytes = dl.content
        else:
            raise RuntimeError("OpenAI Images API boş görsel yanıtı döndürdü.")

        saved_path = _save_normalized_png(img_bytes, "openai", idea)
        return _build_result(saved_path, spec, "OpenAI", selected_model)
    except Exception as exc:
        raise RuntimeError(_format_api_error("OpenAI", exc)) from exc


def generate_concept_gemini(
    turkish_idea: str,
    image_model: str = "gemini-nano-banana-2.1",
    api_key: str | None = None,
    reference_image_path: str | None = None,
) -> ConceptGenerationResult:
    """Optimize a Turkish 3D idea via Gemini 2.5 Flash and render 1024x1024 PNG via Nano Banana 2.1 / 3 Pro."""
    idea = (turkish_idea or "").strip()
    if not idea:
        raise ValueError("Lütfen önce Türkçe bir 3D model fikri yazın.")

    settings = load_settings()
    key = (api_key or settings.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY tanımlı değil. '⚙️ API Anahtarları ve Ayarlar' sekmesinden ekleyin.")

    selected_model = image_model if image_model in GEMINI_IMAGE_MODELS else GEMINI_IMAGE_MODELS[0]
    system_prompt = load_system_prompt()
    client = create_gemini_client(key)

    ref_img: Image.Image | None = None
    if reference_image_path and Path(reference_image_path).exists():
        try:
            with Image.open(reference_image_path) as im:
                ref_img = im.convert("RGB")
                ref_img.thumbnail((768, 768), Image.Resampling.LANCZOS)
        except Exception:
            ref_img = None

    try:
        text_contents: Any = [ref_img, idea] if ref_img is not None else idea
        text_resp = client.models.generate_content(
            model=GEMINI_TEXT_MODEL,
            contents=text_contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        spec = _parse_concept_spec(getattr(text_resp, "text", "") or "", idea)

        img_contents: Any = (
            [ref_img, spec["english_prompt"]] if ref_img is not None else spec["english_prompt"]
        )
        img_resp = client.models.generate_content(
            model=selected_model,
            contents=img_contents,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
                image_config=types.ImageConfig(
                    aspect_ratio="1:1",
                    image_size="1K",
                ),
            ),
        )

        img_bytes: bytes | None = None
        candidates = getattr(img_resp, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw_data = inline.data
                    img_bytes = (
                        base64.b64decode(raw_data)
                        if isinstance(raw_data, str)
                        else bytes(raw_data)
                    )
                    break
            if img_bytes:
                break

        if not img_bytes:
            raise RuntimeError("Gemini yanıtında görsel verisi (inline_data) bulunamadı.")

        saved_path = _save_normalized_png(img_bytes, "gemini", idea)
        return _build_result(saved_path, spec, "Google Gemini", selected_model)
    except Exception as exc:
        raise RuntimeError(_format_api_error("Google Gemini", exc)) from exc
