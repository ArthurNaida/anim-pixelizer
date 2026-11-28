from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


DEFAULT_PROFILE_PATH = Path("profile.json")


@dataclass
class UserProfile:
    """User-specific settings and credentials stored in profile.json."""

    provider: str = "gemini"
    api_key: str = ""
    model: str = "gemini-2.5-flash-image"
    target_size: list[int] | None = None
    palette_png: str | None = None
    reference_path: str | None = None
    frame_count: int | None = None
    columns: int | None = None
    rows: int | None = None
    enable_postprocess: bool = False

    def normalized_target_size(self) -> tuple[int, int] | None:
        """Return (width, height) if target_size is configured."""
        if (
            self.target_size is not None
            and len(self.target_size) == 2
            and int(self.target_size[0]) > 0
            and int(self.target_size[1]) > 0
        ):
            return (int(self.target_size[0]), int(self.target_size[1]))
        return None


def validate_palette_png(path_str: str | None) -> Path | None:
    """Validate that palette path points to an existing .png file."""
    if not path_str:
        return None
    p = Path(path_str).expanduser()
    if p.suffix.lower() != ".png":
        raise ValueError(f"Palette must be a .png file, got: {p}")
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Palette .png file not found: {p}")
    return p


def load_profile(profile_path: Path = DEFAULT_PROFILE_PATH) -> UserProfile:
    """Load UserProfile from JSON file if it exists, otherwise return defaults."""
    if not profile_path.exists():
        return UserProfile()
    with profile_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return UserProfile(
        provider=str(data.get("provider", "gemini")),
        api_key=str(data.get("api_key", "")),
        model=str(data.get("model", "gemini-2.5-flash-image")),
        target_size=data.get("target_size"),
        palette_png=data.get("palette_png"),
        reference_path=data.get("reference_path"),
        frame_count=data.get("frame_count"),
        columns=data.get("columns"),
        rows=data.get("rows"),
        enable_postprocess=bool(data.get("enable_postprocess", False)),
    )


def save_profile(profile: UserProfile, profile_path: Path = DEFAULT_PROFILE_PATH) -> Path:
    """Persist UserProfile to JSON file."""
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(profile), f, indent=2, ensure_ascii=False)
    return profile_path


def _prompt_api_key(current: str) -> str:
    """Prompt for API key only if missing."""
    if current.strip():
        return current.strip()
    while True:
        val = input("Enter AI API key: ").strip()
        if val:
            return val
        print("API key cannot be empty.")


def _prompt_target_size(current: list[int] | None) -> list[int]:
    """Prompt for sprite size (e.g. 64x64 or 64 64) only if missing."""
    if current is not None and len(current) == 2:
        return [int(current[0]), int(current[1])]
    while True:
        raw = input("Enter sprite size (e.g. 32x32 or 64x64): ").strip().lower()
        cleaned = raw.replace("x", " ").replace(",", " ")
        parts = [p for p in cleaned.split() if p]
        if len(parts) == 2 and all(p.isdigit() and int(p) > 0 for p in parts):
            return [int(parts[0]), int(parts[1])]
        print("Invalid size. Example: 32x32 or 64x64.")


def _prompt_palette_png(current: str | None) -> str | None:
    """Prompt for optional .png palette path only if not already set."""
    if current:
        return current
    while True:
        raw = input("Enter path to palette .png (optional, press Enter to skip): ").strip()
        if not raw:
            return None
        try:
            validated = validate_palette_png(raw)
            return str(validated) if validated else None
        except (ValueError, FileNotFoundError) as exc:
            print(f"Invalid palette: {exc}")


def _prompt_reference_path(current: str | None) -> str | None:
    """Prompt for optional reference sprite path only if not already set."""
    if current:
        return current
    while True:
        raw = input("Enter path to reference sprite (optional, press Enter to skip): ").strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if p.exists() and p.is_file():
            return str(p)
        print(f"Reference file not found: {p}")


def _prompt_positive_int(label: str, current: int | None, default: int | None = None) -> int:
    """Prompt for a positive integer only if current is None."""
    if current is not None and int(current) > 0:
        return int(current)
    suffix = f" [default: {default}]" if default is not None else ""
    while True:
        raw = input(f"Enter {label}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        print(f"Please enter a positive integer for {label}.")


def _prompt_description(cli_prompt: str | None) -> str:
    """Prompt for animation description if not provided via CLI flag."""
    if cli_prompt and cli_prompt.strip():
        return cli_prompt.strip()
    while True:
        raw = input("Enter animation description prompt: ").strip()
        if raw:
            return raw
        print("Description prompt cannot be empty.")


def collect_runtime_inputs(
    profile: UserProfile,
    profile_path: Path = DEFAULT_PROFILE_PATH,
    cli_api_key: str | None = None,
    cli_size: tuple[int, int] | None = None,
    cli_palette_png: str | None = None,
    cli_reference_path: str | None = None,
    cli_frame_count: int | None = None,
    cli_columns: int | None = None,
    cli_rows: int | None = None,
    cli_prompt: str | None = None,
    persist: bool = True,
) -> tuple[UserProfile, str]:
    """
    Resolve profile fields from CLI overrides, existing profile, or interactive prompts
    for missing fields only. Returns (updated_profile, description_prompt).
    """
    if cli_api_key:
        profile.api_key = cli_api_key.strip()
    if cli_size:
        profile.target_size = [int(cli_size[0]), int(cli_size[1])]
    if cli_palette_png:
        validate_palette_png(cli_palette_png)
        profile.palette_png = cli_palette_png
    if cli_reference_path:
        profile.reference_path = cli_reference_path
    if cli_frame_count is not None:
        profile.frame_count = int(cli_frame_count)
    if cli_columns is not None:
        profile.columns = int(cli_columns)
    if cli_rows is not None:
        profile.rows = int(cli_rows)

    profile.api_key = _prompt_api_key(profile.api_key)
    profile.target_size = _prompt_target_size(profile.target_size)
    profile.palette_png = _prompt_palette_png(profile.palette_png)
    profile.reference_path = _prompt_reference_path(profile.reference_path)
    profile.frame_count = _prompt_positive_int("frame count", profile.frame_count, default=4)
    profile.columns = _prompt_positive_int("grid columns", profile.columns, default=profile.frame_count)
    profile.rows = _prompt_positive_int("grid rows", profile.rows, default=1)

    if profile.palette_png:
        validate_palette_png(profile.palette_png)

    if persist:
        save_profile(profile, profile_path)

    description = _prompt_description(cli_prompt)
    return profile, description