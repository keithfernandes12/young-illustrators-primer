"""Label-free signals for a served page: does it keep the sketch, and does the input look like training?

Illustration has no ground truth at serving time, so it cannot report accuracy. It can report two things
for every page, cheaply and without keeping any image:

- **Sketch preservation** (decay): ``edge_recall`` is the share of the sketch's stroke pixels that lie
  near an edge in the generated page. ``control_recall`` is the same against the sketch rotated 180°,
  a negative control that says how much recall any busy page gets by chance. ``sketch_lift`` is the
  difference. A model that starts ignoring the drawing shows up as a falling lift.
- **Input shape** (drift): ``stroke_share`` and ``bbox_share`` of the control image describe how much
  of the canvas the drawing covers. A change in their distribution (photos instead of crayon, tiny
  doodles, filled-in colouring) is the input drift that matters for ControlNet-Scribble.

All numbers are aggregates of pixels; none can reconstruct the drawing.

Thresholds require calibration against the approved validation set before alerts are enabled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

#: Pixels of slack between a stroke and a page edge. ControlNet keeps shapes, not exact lines.
TOLERANCE_PX = 4
#: Gradient strength (0-255, after a 1px blur) that counts as an edge in the page.
EDGE_THRESHOLD = 16


@dataclass(frozen=True)
class PageQuality:
    edge_recall: float
    control_recall: float
    stroke_share: float
    bbox_share: float

    @property
    def sketch_lift(self) -> float:
        return round(self.edge_recall - self.control_recall, 4)

    def as_dict(self) -> dict[str, float]:
        return {
            "edge_recall": self.edge_recall,
            "control_recall": self.control_recall,
            "sketch_lift": self.sketch_lift,
            "stroke_share": self.stroke_share,
            "bbox_share": self.bbox_share,
        }


def _strokes(control: Image.Image) -> np.ndarray:
    return np.asarray(control.convert("L")) > 128


def _near_edges(page: Image.Image, size: tuple[int, int]) -> np.ndarray:
    gray = page.convert("L").resize(size).filter(ImageFilter.GaussianBlur(1)).filter(ImageFilter.FIND_EDGES)
    edges = Image.fromarray(((np.asarray(gray) > EDGE_THRESHOLD) * 255).astype("uint8"))
    return np.asarray(edges.filter(ImageFilter.MaxFilter(2 * TOLERANCE_PX + 1))) > 0


def _recall(strokes: np.ndarray, near: np.ndarray) -> float:
    total = int(strokes.sum())
    return round(float((strokes & near).sum()) / total, 4) if total else 0.0


def page_quality(control: Image.Image, page: Image.Image) -> PageQuality:
    """Quality of one page against the white-on-black control image it was conditioned on."""
    strokes = _strokes(control)
    near = _near_edges(page, control.size)
    rows, cols = np.nonzero(strokes)
    bbox = ((rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)) if rows.size else 0
    return PageQuality(
        edge_recall=_recall(strokes, near),
        control_recall=_recall(np.rot90(strokes, 2), near),
        stroke_share=round(float(strokes.mean()), 4),
        bbox_share=round(float(bbox) / strokes.size, 4),
    )
