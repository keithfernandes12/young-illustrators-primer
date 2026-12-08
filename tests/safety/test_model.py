"""How `SafetyClassifierModel` composes its layers: the rules, not the policy."""

from __future__ import annotations

import pytest

from primer.safety.interface import SafetyVerdict
from primer.safety.model import SafetyClassifierModel


class _Flags:
    def __init__(self, category: str) -> None:
        self.category = category
        self.calls = 0

    def check(self, text: str) -> SafetyVerdict:
        self.calls += 1
        return SafetyVerdict(flagged=True, category=self.category, reason=f"layer: {self.category}")


class _Clean:
    def __init__(self) -> None:
        self.calls = 0

    def check(self, text: str) -> SafetyVerdict:
        self.calls += 1
        return SafetyVerdict(flagged=False)


def test_no_layers_is_refused_because_it_would_flag_nothing() -> None:
    with pytest.raises(ValueError):
        SafetyClassifierModel(layers=[])


def test_the_default_refuses_a_weapon_and_passes_a_cat() -> None:
    model = SafetyClassifierModel()
    assert model.check("knife").flagged is True
    assert model.check("a cat in the garden").flagged is False


def test_a_later_layer_that_flags_refuses() -> None:
    model = SafetyClassifierModel(layers=[_Clean(), _Flags("second")])
    assert model.check("anything").category == "second"


def test_the_first_flag_wins_and_later_layers_are_not_asked() -> None:
    first, second = _Flags("first"), _Flags("second")
    verdict = SafetyClassifierModel(layers=[first, second]).check("anything")
    assert verdict.category == "first"
    assert (first.calls, second.calls) == (1, 0)


def test_second_net_is_consulted_after_the_blocklist_passes() -> None:
    net = _Flags("net")
    model = SafetyClassifierModel(second_net=net)
    assert model.check("a cat in the garden").category == "net"
    assert net.calls == 1
    assert model.check("knife").category != "net"
    assert net.calls == 1
