"""Experiment driver + failure attribution.

Attribution answers the question a success-rate table cannot: *which*
faults are actually costing episodes? For each fault kind we compute a
counterfactual -- rerun the same task with only that fault kind removed --
and measure how many failures it flips to successes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .agent import AgentRunner, Episode, HealConfig
from .faults import DEFAULT_MIX, FaultInjector, FaultKind
from .mock_llm import build_world


@dataclass
class RunSummary:
    fault_rate: float
    config: str
    n_tasks: int
    success_rate: float
    mean_steps: float
    p50_latency_ms: float
    total_faults: int
    healed: int


def run_sweep(
    fault_rates: list[float],
    configs: list[HealConfig],
    n_tasks: int = 200,
    seed: int = 0,
    naive: bool = True,
) -> list[RunSummary]:
    world, tasks = build_world(seed, n_tasks)
    out: list[RunSummary] = []
    for rate in fault_rates:
        for cfg in configs:
            injector = FaultInjector(rate, seed=seed * 1000 + 1)
            runner = AgentRunner(world, injector, cfg, naive=naive)
            eps = [runner.run(t) for t in tasks]
            succ = sum(e.success for e in eps)
            lat = sorted(e.latency_ms for e in eps)
            out.append(
                RunSummary(
                    fault_rate=rate,
                    config=cfg.label,
                    n_tasks=n_tasks,
                    success_rate=succ / n_tasks,
                    mean_steps=sum(e.steps for e in eps) / n_tasks,
                    p50_latency_ms=lat[len(lat) // 2],
                    total_faults=sum(len(e.faults) for e in eps),
                    healed=sum(e.healed for e in eps),
                )
            )
    return out


@dataclass
class Attribution:
    fault_kind: str
    failures_with: int
    failures_without: int

    @property
    def flipped(self) -> int:
        return self.failures_with - self.failures_without


def attribute(
    fault_rate: float = 0.4,
    n_tasks: int = 150,
    seed: int = 1,
    naive: bool = True,
    config: HealConfig | None = None,
) -> list[Attribution]:
    """Leave-one-fault-out attribution with a shared dice stream.

    Every run uses the same seed and the same task order. Disabling one
    kind consumes its dice roll without applying it, so the *only*
    difference between two runs is whether that kind can fire. This is a
    clean counterfactual: the flipped count is caused by that kind alone.
    """
    world, tasks = build_world(seed, n_tasks)
    cfg = config or HealConfig()

    def failures(disabled: set[FaultKind]) -> int:
        injector = FaultInjector(fault_rate, seed=seed * 977 + 3, disabled=disabled)
        runner = AgentRunner(world, injector, cfg, naive=naive)
        return sum(1 for t in tasks if not runner.run(t).success)

    full = failures(set())
    results: list[Attribution] = []
    for kind in FaultKind:
        results.append(Attribution(kind.value, full, failures({kind})))
    results.sort(key=lambda a: a.flipped, reverse=True)
    return results


def save_json(rows, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(r) if not hasattr(r, "__dict__") else vars(r) for r in rows],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
