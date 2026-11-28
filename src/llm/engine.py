from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from pathlib import Path
from PIL import Image


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationResult:
    """Result of a raw sprite-sheet generation call."""

    sheet_path: Path
    prompt_used: str
    provider: str
    model: str


def _save_sheet_on_white_bg(raw_bytes: bytes, output_path: Path) -> Path:
    """Decode generated image bytes and composite onto a strictly solid white (#FFFFFF) canvas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgba = img.convert("RGBA")

    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
    composited.save(output_path, format="PNG")
    return output_path


def _generate_with_gemini(
    api_key: str,
    model: str,
    prompt_text: str,
    reference_path: Path | None,
    output_path: Path,
) -> Path:
    """Execute image generation request via google-genai SDK."""
    if not api_key:
        raise ValueError("Gemini API key is missing.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is required for Gemini generation. "
            "Install it with: pip install google-genai"
        ) from exc

    client = genai.Client(api_key=api_key)
    contents: list[object] = [prompt_text]

    if reference_path is not None:
        if not reference_path.exists():
            raise FileNotFoundError(f"Reference image not found: {reference_path}")
        ref_bytes = reference_path.read_bytes()
        suffix = reference_path.suffix.lower()
        mime_type = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
        contents.append(types.Part.from_bytes(data=ref_bytes, mime_type=mime_type))

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )

    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            data = getattr(inline_data, "data", None)
            if data:
                if isinstance(data, str):
                    import base64
                    raw_bytes = base64.b64decode(data)
                else:
                    raw_bytes = bytes(data)
                return _save_sheet_on_white_bg(raw_bytes, output_path)

    raise RuntimeError(f"Model '{model}' did not return image data in response.")


def generate_sprite_sheet(
    prompt_text: str,
    output_path: Path,
    api_key: str,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash-image",
    reference_path: Path | None = None,
) -> GenerationResult:
    """Generate a raw sprite sheet using the configured provider (currently 'gemini')."""
    normalized_provider = provider.strip().lower()
    logger.info(
        "Generating sprite sheet via provider='%s', model='%s' -> '%s'",
        normalized_provider,
        model,
        output_path,
    )

    if normalized_provider == "gemini":
        saved = _generate_with_gemini(
            api_key=api_key,
            model=model,
            prompt_text=prompt_text,
            reference_path=reference_path,
            output_path=output_path,
        )
    else:
        raise NotImplementedError(
            f"Provider '{provider}' is not supported yet. Currently only 'gemini' is implemented."
        )

    return GenerationResult(
        sheet_path=saved,
        prompt_used=prompt_text,
        provider=normalized_provider,
        model=model,
    )