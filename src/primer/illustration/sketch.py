"""Turn the child's drawing into the control image ControlNet-Scribble conditions on.

Two steps, kept apart so each can be tested without model weights:

- ``load_drawing`` resolves a ``drawing_ref`` -- the durable handle the ``Illustrator`` contract
  defines -- to the original upload's bytes.
- ``prepare_sketch`` turns those bytes into what ControlNet-Scribble v1.1 expects: white strokes on
  black, square, at the generation size.

The drawing is a child's. Nothing here logs it, writes it anywhere, or derives a name from it.
"""

from __future__ import annotations

import io
import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

#: Schemes `load_drawing` resolves, from the `drawing_ref` definition in `interface.py`.
READABLE_SCHEMES = ("file", "gs")

#: The largest drawing decoded, in pixels. Above a 48 MP phone camera's full-resolution photo, and
#: below Pillow's own decompression-bomb limit (about 89 MP), between which Pillow would only warn and
#: decode the image at full size. A mostly blank scan compresses small, so the file size is no guard.
MAX_DRAWING_PIXELS = 64_000_000

#: The least a pixel must stand out from the paper (out of 255) to count as stroke. The threshold sits
#: halfway between the paper and the strongest ink, but never closer to the paper than this, so faint
#: pencil and yellow crayon survive while the grain of a phone photo's paper does not.
MIN_STROKE_CONTRAST = 24

#: After shrinking, an output pixel is stroke if at least this share of it (out of 255) was stroke.
#: 32 keeps a 1 px line through an 8x shrink, which is a 4000 px phone photo at 512.
MIN_STROKE_COVERAGE = 32

#: A control image this full of stroke is not a line drawing: the paper itself was read as stroke.
MAX_STROKE_SHARE = 0.25

#: The edge of a drawing is paper. When more of the outermost pixel ring than this reads as stroke,
#: the paper level was misjudged -- a strip of dark table around the page, or a page coloured in so
#: heavily that the median is the ink -- and the control image would trace the wrong thing.
MAX_EDGE_STROKE_SHARE = 0.5


class DrawingError(ValueError):
    """The drawing, or its reference, cannot be used. The caller's problem, and its message is written to
    be shown: it never contains the drawing or its reference. A ``ValueError``, so existing callers that
    catch that still do."""


class DrawingReadError(OSError):
    """The drawing could not be read, and it is the server's problem, not the drawing's.

    A 403 from Cloud Storage (the worker's own permissions), a network failure or timeout after the
    client's retries, a local permission error: nothing the caller can fix by sending another drawing,
    so it must reach the caller as a 5xx (and the 5xx alert), not as a 422. Its message, like
    ``DrawingError``'s, never contains the drawing reference.
    """


#: Read failures that mean the reference names no readable drawing: the caller's problem (422).
#: Every other ``OSError`` is ``DrawingReadError``.
MISSING_DRAWING_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError)


def _read_file(ref: str) -> bytes:
    parsed = urlparse(ref)
    if parsed.netloc not in ("", "localhost"):
        raise DrawingError("file:// drawing_ref must not name a host")
    # url2pathname, not the bare path: on Windows `file:///C:/x` has the path `/C:/x`, which is not
    # absolute there. It also undoes percent-encoding.
    path = Path(url2pathname(parsed.path))
    if not path.is_absolute():
        raise DrawingError("file:// drawing_ref must be an absolute path")
    return path.read_bytes()  # an OSError here names the file; load_drawing strips it


def keep_drawing_refs_out_of_logs() -> None:
    """Silence the GCS client's own failure logs, which name the object -- the child's drawing.

    gcsfs logs a request it gives up on with ``logger.exception``, at ERROR, and the message holds the
    request URL with the object name in it. It installs no handler, so Python's last-resort handler
    prints it to stderr, which on Cloud Run is Cloud Logging. Only CRITICAL is let through. The failure
    itself still surfaces: ``load_drawing`` raises, and the worker logs its type.
    """
    logging.getLogger("gcsfs").setLevel(logging.CRITICAL)


def _read_gs(ref: str) -> bytes:
    import fsspec  # imported here so a file:// read never touches the GCS client

    keep_drawing_refs_out_of_logs()
    with fsspec.open(ref, "rb") as handle:
        data: bytes = handle.read()
    return data


DEFAULT_READERS: dict[str, Callable[[str], bytes]] = {"file": _read_file, "gs": _read_gs}


def load_drawing(drawing_ref: str, readers: dict[str, Callable[[str], bytes]] | None = None) -> bytes:
    """The original upload's bytes for a ``gs://`` or ``file://`` drawing reference.

    Anything else is refused rather than guessed at: ``fixture://`` resolves to nothing by contract,
    and an ``http(s)://`` ref would mean fetching a child's drawing from somewhere unvetted.
    """
    if not drawing_ref:
        raise DrawingError("drawing_ref is empty")
    scheme = urlparse(drawing_ref).scheme
    if scheme not in READABLE_SCHEMES:
        raise DrawingError(f"drawing_ref must use one of {READABLE_SCHEMES}")
    reader = (readers or DEFAULT_READERS)[scheme]
    # The OS error carries the path, and the path can be the child's file name. Raising inside the
    # `except` would still attach it as `__context__` (even with `from None`), where anything that
    # logs or inspects the chain can read it, so the replacement is raised outside the handler.
    data = b""
    missing = False
    failure: str | None = None
    try:
        data = reader(drawing_ref)
    except MISSING_DRAWING_ERRORS:
        missing = True
    except OSError as error:
        failure = type(error).__name__
    if missing:
        raise DrawingError("the drawing could not be read from its drawing_ref")
    if failure is not None:
        raise DrawingReadError(f"reading the drawing failed on the server side ({failure})")
    if not data:
        raise DrawingError("drawing_ref resolved to an empty file")
    return data


def prepare_sketch(data: bytes, size: int = 512) -> Image.Image:
    """White strokes on black, padded to a square and resized to ``size`` x ``size``, RGB.

    Children draw dark lines on light paper; the scribble model was trained on the opposite. The
    paper level is the median brightness, which holds when a phone photo's edges are in shadow: when
    the drawing as a whole is darker than that, the lines are darker than the paper and the image is
    inverted. A drawing that is already light-on-dark (the synthetic baseline sketch) is left as it is.
    Transparency is paper.

    Three control images are refused rather than generated from, because the page would then claim a
    sketch it never followed: one with no strokes, one that is mostly stroke, and one whose edge
    reads as stroke. The last two mean the paper was misjudged; cropping to the paper is KAN-119.

    A drawing over ``MAX_DRAWING_PIXELS`` is refused before it is decoded.
    """
    too_large = False
    try:
        # Pillow warns above its own limit and raises above twice that; both are this check's to make.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))  # reads the header only, so the size is known cheaply
        too_large = image.width * image.height > MAX_DRAWING_PIXELS
        if not too_large:
            image.load()
    except Image.DecompressionBombError:
        # Not an OSError, so without this it reached the worker's catch-all as a 500.
        too_large = True
    except (UnidentifiedImageError, OSError) as error:
        raise DrawingError("the drawing is not a readable image") from error
    if too_large:
        raise DrawingError(f"the drawing is larger than {MAX_DRAWING_PIXELS // 1_000_000} megapixels")

    gray = _on_paper(ImageOps.exif_transpose(image)).convert("L")
    paper = _percentile(gray, 0.50)
    if ImageStat.Stat(gray).mean[0] <= paper:
        gray = ImageOps.invert(gray)
        paper = 255 - paper
    threshold = paper + max(MIN_STROKE_CONTRAST, (_percentile(gray, 0.99) - paper) / 2)
    strokes = gray.point(lambda value: 255 if value >= threshold else 0)

    if strokes.histogram()[255] > strokes.width * strokes.height * MAX_STROKE_SHARE:
        raise DrawingError("strokes cover more than 25% of the drawing")
    if _edge_stroke_share(strokes) > MAX_EDGE_STROKE_SHARE:
        raise DrawingError("the edge of the drawing reads as strokes; photograph the paper alone")

    # Pad rather than stretch: squashing a tall drawing changes the shapes ControlNet must keep.
    side = max(strokes.size)
    square = Image.new("L", (side, side), 0)
    square.paste(strokes, ((side - strokes.width) // 2, (side - strokes.height) // 2))
    # Average over each output pixel's area, then keep any pixel a stroke covers enough of. Sampling
    # one source pixel per output pixel drops crayon lines thinner than the shrink factor.
    shrunk = square.resize((size, size), Image.Resampling.BOX)
    control = shrunk.point(lambda value: 255 if value >= MIN_STROKE_COVERAGE else 0)
    if control.getextrema()[1] == 0:
        raise DrawingError("no strokes found in the drawing")
    return control.convert("RGB")


def _on_paper(image: Image.Image) -> Image.Image:
    """Flatten transparency onto white: a canvas export's transparent background is the paper."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(paper, rgba)
    return image


def _percentile(gray: Image.Image, share: float) -> float:
    """The brightness below which ``share`` of the pixels fall."""
    histogram = gray.histogram()
    target = share * sum(histogram)
    seen = 0
    for value, count in enumerate(histogram):
        seen += count
        if seen >= target:
            return float(value)
    return 255.0


def _edge_stroke_share(strokes: Image.Image) -> float:
    """Share of the outermost pixel ring that is stroke (255)."""
    width, height = strokes.size
    edges = [
        (0, 0, width, 1),
        (0, height - 1, width, height),
        (0, 1, 1, height - 1),
        (width - 1, 1, width, height - 1),
    ]
    stroke = sum(strokes.crop(box).histogram()[255] for box in edges)
    return stroke / (2 * width + 2 * max(height - 2, 0))
