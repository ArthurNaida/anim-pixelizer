from __future__ import annotations

from pathlib import Path
from PIL import Image

from llm.layout import SheetLayout
from llm.profile import validate_palette_png


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt_template(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    """Load a prompt template file from prompts_dir."""
    path = prompts_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def extract_palette_hex_from_png(palette_png: str | Path | None, max_colors: int = 48) -> list[str]:
    """Extract unique RGB hex colors from a .png palette image."""
    if not palette_png:
        return []
    validated = validate_palette_png(str(palette_png))
    assert validated is not None

    with Image.open(validated) as img:
        rgba = img.convert("RGBA")
        pixels = rgba.getdata()

    seen: set[str] = set()
    hex_colors: list[str] = []
    for r, g, b, a in pixels:
        if a == 0:
            continue
        hex_code = f"#{r:02X}{g:02X}{b:02X}"
        if hex_code not in seen:
            seen.add(hex_code)
            hex_colors.append(hex_code)
            if len(hex_colors) >= max_colors:
                break
    return hex_colors


def build_sprite_sheet_prompt(
    user_prompt: str,
    layout: SheetLayout,
    palette_png: str | Path | None = None,
    has_reference: bool = False,
    retry_feedback: str | None = None,
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Build full sprite-sheet prompt from templates, layout, palette .png, and optional feedback."""
    base_template = load_prompt_template("sprite_sheet.txt", prompts_dir=prompts_dir)

    palette_colors = extract_palette_hex_from_png(palette_png)
    if palette_colors:
        palette_instruction = (
            "Color palette guidance (prefer these colors): " + ", ".join(palette_colors) + "."
        )
    else:
        palette_instruction = ""

    if has_reference:
        reference_instruction = (
            "Use the attached reference image as the visual identity, outfit, and style anchor."
        )
    else:
        reference_instruction = ""

    prompt_text = base_template.format(
        columns=layout.columns,
        rows=layout.rows,
        frame_count=layout.frame_count,
        sprite_width=layout.sprite_width,
        sprite_height=layout.sprite_height,
        sheet_width=layout.sheet_width,
        sheet_height=layout.sheet_height,
        palette_instruction=palette_instruction,
        reference_instruction=reference_instruction,
        user_prompt=user_prompt.strip(),
    )

    if retry_feedback and retry_feedback.strip():
        retry_template = load_prompt_template("retry_feedback.txt", prompts_dir=prompts_dir)
        retry_block = retry_template.format(
            feedback=retry_feedback.strip(),
            frame_count=layout.frame_count,
            columns=layout.columns,
            rows=layout.rows,
        )
        prompt_text = f"{prompt_text}\n\n{retry_block}"

    return prompt_text