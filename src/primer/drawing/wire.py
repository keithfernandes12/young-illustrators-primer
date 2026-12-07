"""A `DrawingAnalysis` as JSON and back: the body the drawing worker returns and its client reads (S6m).

One module for both sides, so the worker and the client cannot drift. Every field of the interface's
dataclasses travels; nothing is added. `body_type` travels as its string value and is checked against
`BodyType` on the way back, so a value the client does not know fails loudly instead of becoming a
reposing branch nobody wrote.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from primer.drawing.interface import BodyType, Candidate, Character, DrawingAnalysis, Keypoint


def to_wire(analysis: DrawingAnalysis) -> dict[str, Any]:
    out = asdict(analysis)
    for character in out["characters"]:
        character["body_type"] = str(character["body_type"])
    return out


def from_wire(body: dict[str, Any]) -> DrawingAnalysis:
    """The analysis back from `to_wire`'s JSON. Raises ValueError on anything malformed."""
    try:
        characters = tuple(
            Character(
                label=str(c["label"]),
                confidence=float(c["confidence"]),
                embedding=tuple(float(v) for v in c.get("embedding", ())),
                candidates=tuple(
                    Candidate(label=str(k["label"]), confidence=float(k["confidence"]))
                    for k in c.get("candidates", ())
                ),
                body_type=BodyType(c.get("body_type", BodyType.UNKNOWN)),
                crop_ref=str(c.get("crop_ref", "")),
                mask_ref=str(c.get("mask_ref", "")),
                keypoints=tuple(
                    Keypoint(
                        name=str(p["name"]), x=float(p["x"]), y=float(p["y"]), visible=bool(p["visible"])
                    )
                    for p in c.get("keypoints", ())
                ),
                reference_image_ref=str(c.get("reference_image_ref", "")),
                approved=bool(c.get("approved", False)),
            )
            for c in body["characters"]
        )
        return DrawingAnalysis(description=str(body.get("description", "")), characters=characters)
    except (KeyError, TypeError) as error:
        raise ValueError(f"not a drawing analysis: {type(error).__name__} {error}") from error
