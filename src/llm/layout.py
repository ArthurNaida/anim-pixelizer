from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SheetLayout:
    """Calculated grid and canvas dimensions for a sprite sheet."""

    frame_count: int
    columns: int
    rows: int
    sprite_width: int
    sprite_height: int
    sheet_width: int
    sheet_height: int


def resolve_grid(
    frame_count: int,
    columns: int | None = None,
    rows: int | None = None,
) -> tuple[int, int]:
    """
    Resolve (columns, rows) for frame_count frames.
    Ensures columns * rows >= frame_count.
    """
    if frame_count <= 0:
        raise ValueError(f"frame_count must be positive, got {frame_count}")

    if columns is not None and rows is not None:
        if columns <= 0 or rows <= 0:
            raise ValueError(f"columns and rows must be positive, got {columns}x{rows}")
        if columns * rows < frame_count:
            raise ValueError(
                f"Grid {columns}x{rows} ({columns * rows} cells) cannot fit {frame_count} frames"
            )
        return columns, rows

    if columns is not None:
        if columns <= 0:
            raise ValueError(f"columns must be positive, got {columns}")
        computed_rows = math.ceil(frame_count / columns)
        return columns, computed_rows

    if rows is not None:
        if rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        computed_columns = math.ceil(frame_count / rows)
        return computed_columns, rows

    # Default to a single horizontal strip when neither columns nor rows is given.
    return frame_count, 1


def calculate_sheet_layout(
    sprite_size: tuple[int, int],
    frame_count: int,
    columns: int | None = None,
    rows: int | None = None,
) -> SheetLayout:
    """Calculate sprite sheet dimensions from sprite size and grid layout."""
    sprite_w, sprite_h = int(sprite_size[0]), int(sprite_size[1])
    if sprite_w <= 0 or sprite_h <= 0:
        raise ValueError(f"sprite_size must contain positive integers, got {sprite_size}")

    cols, rws = resolve_grid(frame_count=frame_count, columns=columns, rows=rows)
    return SheetLayout(
        frame_count=frame_count,
        columns=cols,
        rows=rws,
        sprite_width=sprite_w,
        sprite_height=sprite_h,
        sheet_width=sprite_w * cols,
        sheet_height=sprite_h * rws,
    )