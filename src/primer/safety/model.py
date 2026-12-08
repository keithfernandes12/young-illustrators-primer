"""The real safety implementation. Weights load lazily, never at import time.

Importing this module must stay cheap: the serving layer imports every area, and a test that
imports it must not pull a checkpoint off disk or out of GCS.

**What this is, and what it is not.** `SafetyClassifierModel` composes layers and judges nothing
itself. Today there is one layer, the policy blocklist, which is deterministic, needs no weights
and runs on every request. A second layer -- an off-the-shelf toxicity classifier -- is the next
slice; the slot is here, and `second_net` takes it, so wiring it later changes no caller.

**Neither layer is sufficient, and the composition does not pretend otherwise.** A blocklist
catches the named and misses everything phrased around it. A toxicity classifier is trained on
adult internet abuse -- insults, obscenity, identity hate -- and is blindest to exactly the
categories that matter most for a five-year-old: a page that is frightening while polite, a story
that teaches a child to keep a secret from a parent, a request for a medicine dose. That is why
the blocklist is the primary instrument here and not the fallback, which is the owner's decision
of 2026-12-07.

**Any layer flagging refuses.** There is no vote and no score to tune: this is the last check
before a child sees anything, and a disagreement between two safety layers is not a reason to
serve the page.
"""

from __future__ import annotations

from collections.abc import Sequence

from primer.safety.interface import SafetyClassifier, SafetyVerdict
from primer.safety.policy import PolicyBlocklist


class SafetyClassifierModel:
    """The production safety implementation. Satisfies `interface.SafetyClassifier`.

    `layers` is the ordered list of checks. The default is the policy blocklist alone, which is
    hermetic, so constructing this in a test, in CI or in the golden runner costs nothing and
    reaches no network.
    """

    def __init__(
        self,
        model_uri: str | None = None,
        *,
        layers: Sequence[SafetyClassifier] | None = None,
        second_net: SafetyClassifier | None = None,
    ) -> None:
        self._model_uri = model_uri
        if layers is not None:
            self.layers: tuple[SafetyClassifier, ...] = tuple(layers)
        else:
            blocklist: SafetyClassifier = PolicyBlocklist()
            self.layers = (blocklist, second_net) if second_net is not None else (blocklist,)
        if not self.layers:
            # An empty composition flags nothing and looks exactly like a pass, which is the one
            # failure this stage must never have.
            raise ValueError("a safety classifier with no layers would refuse nothing")

    def check(self, text: str) -> SafetyVerdict:
        """Judge one piece of text. The first layer to refuse decides."""
        for layer in self.layers:
            verdict = layer.check(text)
            if verdict.flagged:
                return verdict
        return SafetyVerdict(flagged=False)
