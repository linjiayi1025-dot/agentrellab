"""Fault taxonomy and injection engine.

Every fault is anchored to a real production failure mode observed in
tool-using LLM agents. Each kind declares *where* it attaches to the
tool-call lifecycle, so the injection engine and the healing layer can
agree on hook points without hard-coding names.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum


class Hook(str, Enum):
    """Where in the tool-call lifecycle a fault attaches."""

    ARGS = "args"          # before the tool is dispatched
    TRANSPORT = "transport"  # while the call is in flight
    RESULT = "result"      # after the tool returned


class FaultKind(str, Enum):
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    RATE_LIMIT = "rate_limit"
    MALFORMED_ARGS = "malformed_args"
    HALLUCINATED_TOOL = "hallucinated_tool"
    POISONED_RETRIEVAL = "poisoned_retrieval"
    CONTEXT_OVERFLOW = "context_overflow"
    TRUNCATED_OUTPUT = "truncated_output"


#: Default prevalence of each fault kind inside a fault mix. Values are
#: weights, not probabilities -- the engine normalises them.
DEFAULT_MIX: dict[FaultKind, float] = {
    FaultKind.TIMEOUT: 0.18,
    FaultKind.SERVER_ERROR: 0.12,
    FaultKind.RATE_LIMIT: 0.10,
    FaultKind.MALFORMED_ARGS: 0.16,
    FaultKind.HALLUCINATED_TOOL: 0.10,
    FaultKind.POISONED_RETRIEVAL: 0.14,
    FaultKind.CONTEXT_OVERFLOW: 0.10,
    FaultKind.TRUNCATED_OUTPUT: 0.10,
}


HOOK_OF: dict[FaultKind, Hook] = {
    FaultKind.TIMEOUT: Hook.TRANSPORT,
    FaultKind.SERVER_ERROR: Hook.TRANSPORT,
    FaultKind.RATE_LIMIT: Hook.TRANSPORT,
    FaultKind.MALFORMED_ARGS: Hook.ARGS,
    FaultKind.HALLUCINATED_TOOL: Hook.ARGS,
    FaultKind.POISONED_RETRIEVAL: Hook.RESULT,
    FaultKind.CONTEXT_OVERFLOW: Hook.RESULT,
    FaultKind.TRUNCATED_OUTPUT: Hook.RESULT,
}


@dataclass(frozen=True)
class FaultEvent:
    """A single injected fault, recorded for attribution."""

    kind: FaultKind
    tool: str
    step: int
    detail: str = ""

    def __str__(self) -> str:  # pragma: no cover - debug helper
        return f"{self.kind.value}@{self.tool}#{self.step}"


@dataclass
class FaultLog:
    """Ordered record of every fault injected during one episode."""

    events: list[FaultEvent] = field(default_factory=list)

    def record(self, kind: FaultKind, tool: str, step: int, detail: str = "") -> None:
        self.events.append(FaultEvent(kind, tool, step, detail))

    def __len__(self) -> int:
        return len(self.events)

    def kinds(self) -> list[FaultKind]:
        return [e.kind for e in self.events]


class FaultInjector:
    """Decides, per tool call, whether a fault fires and which one.

    Determinism is a hard requirement: the same seed and the same call
    sequence must produce the same faults, otherwise no two experiment
    runs are comparable.
    """

    def __init__(
        self,
        fault_rate: float,
        mix: dict[FaultKind, float] | None = None,
        seed: int = 0,
        disabled: set[FaultKind] | None = None,
    ) -> None:
        if not 0.0 <= fault_rate <= 1.0:
            raise ValueError("fault_rate must be in [0, 1]")
        self.fault_rate = fault_rate
        self.mix = dict(mix or DEFAULT_MIX)
        self.disabled = disabled or set()
        self._rng = random.Random(seed)
        self._decisions: dict[tuple[str, int], FaultKind | None] = {}
        kinds = list(self.mix)
        weights = [self.mix[k] for k in kinds]
        total = sum(weights)
        self._kinds = kinds
        self._cum: list[float] = []
        acc = 0.0
        for w in weights:
            acc += w / total
            self._cum.append(acc)

    def maybe_inject(
        self, tool: str, step: int, hook: Hook, episode: str = ""
    ) -> FaultKind | None:
        """Return the fault to inject at ``hook`` for this call, if any.

        One call passes through several hooks. The dice are rolled once
        per call -- cached by ``(episode, step)`` -- so a call cannot be
        hit twice, and step numbers restart cleanly for each episode.
        """

        if self.fault_rate <= 0.0:
            return None
        key = (episode, step)
        if key not in self._decisions:
            kind: FaultKind | None = None
            if self._rng.random() < self.fault_rate:
                kind = self._sample_kind()
                # A disabled kind still consumes the same dice roll, so
                # enabling/disabling one kind leaves every other decision
                # untouched. That is what makes attribution a clean
                # counterfactual rather than a re-roll.
                if kind in self.disabled:
                    kind = None
            self._decisions[key] = kind
        kind = self._decisions[key]
        if kind is None or HOOK_OF[kind] is not hook:
            return None
        return kind

    def _sample_kind(self) -> FaultKind:
        r = self._rng.random()
        for kind, edge in zip(self._kinds, self._cum):
            if r <= edge:
                return kind
        return self._kinds[-1]
