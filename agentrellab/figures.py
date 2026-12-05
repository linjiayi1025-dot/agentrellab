"""Generate the report figures. Run after evaluate.run_sweep/attribute."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .agent import HealConfig
from .evaluate import attribute, run_sweep

# A CJK-capable font is optional; fall back to DejaVu Sans and keep the
# chart readable through the English labels on every axis.
_CJK = None
for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
        _CJK = name
        break
    except Exception:
        continue
if _CJK:
    plt.rcParams["font.sans-serif"] = [_CJK]
    plt.rcParams["axes.unicode_minus"] = False


CFG_COLORS = {
    "naive": "#c0392b",
    "retry": "#e67e22",
    "retry+schema": "#f1c40f",
    "retry+schema+sanitize": "#27ae60",
    "retry+schema+sanitize+breaker": "#2980b9",
}


def fig_healing_curve(outdir: str = "docs") -> str:
    rates = [i / 20 for i in range(0, 17)]
    configs = [
        HealConfig(),
        HealConfig(retry=True),
        HealConfig(retry=True, schema_repair=True),
        HealConfig(retry=True, schema_repair=True, sanitize=True),
        HealConfig(True, True, True, True),
    ]
    rows = run_sweep(rates, configs, n_tasks=200, seed=2)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    for cfg in configs:
        xs = [r.fault_rate * 100 for r in rows if r.config == cfg.label]
        ys = [r.success_rate * 100 for r in rows if r.config == cfg.label]
        ax.plot(
            xs,
            ys,
            marker="o",
            ms=3.2,
            lw=2,
            color=CFG_COLORS.get(cfg.label, "#555"),
            label=cfg.label,
        )
    ax.axhline(100, color="#999", lw=0.8, ls=":")
    ax.set_xlabel("Fault injection rate (%)")
    ax.set_ylabel("Task success rate (%)")
    ax.set_title("Reliability ladder: each healing layer recovers more of the loss")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    path = f"{outdir}/fig_healing_curve.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_attribution(outdir: str = "docs") -> str:
    naive = attribute(0.4, 150, seed=1)
    healed = attribute(0.4, 150, seed=1, config=HealConfig(True, True, True, True))

    labels = [r.fault_kind for r in naive]
    n_vals = [r.flipped for r in naive]
    h_map = {r.fault_kind: r.flipped for r in healed}
    h_vals = [h_map[k] for k in labels]

    import numpy as np

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=160)
    ax.barh(y - 0.2, n_vals, height=0.4, color="#c0392b", label="naive agent")
    ax.barh(y + 0.2, h_vals, height=0.4, color="#27ae60", label="fully healed")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Failures caused by this fault kind (leave-one-out)")
    ax.set_title("Which faults actually cost episodes -- before vs after healing")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = f"{outdir}/fig_attribution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_robustness_profile(outdir: str = "docs") -> str:
    """Success rate per single fault kind, isolated, at a fixed rate."""
    from .faults import FaultInjector, FaultKind
    from .mock_llm import build_world
    from .agent import AgentRunner

    world, tasks = build_world(0, 120)
    kinds = list(FaultKind)
    naive_vals, healed_vals = [], []
    for k in kinds:
        inj = FaultInjector(0.3, {k: 1.0}, seed=5)
        runner = AgentRunner(world, inj, HealConfig(), naive=True)
        naive_vals.append(sum(runner.run(t).success for t in tasks) / len(tasks) * 100)
        inj = FaultInjector(0.3, {k: 1.0}, seed=5)
        runner = AgentRunner(world, inj, HealConfig(True, True, True, True), naive=True)
        healed_vals.append(sum(runner.run(t).success for t in tasks) / len(tasks) * 100)

    import numpy as np

    y = np.arange(len(kinds))
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=160)
    ax.barh(y - 0.2, naive_vals, height=0.4, color="#c0392b", label="naive")
    ax.barh(y + 0.2, healed_vals, height=0.4, color="#2980b9", label="healed")
    ax.set_yticks(y)
    ax.set_yticklabels([k.value for k in kinds])
    ax.invert_yaxis()
    ax.set_xlabel("Task success rate (%)")
    ax.set_xlim(0, 105)
    ax.set_title("Isolated fault impact @ 30% injection rate")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = f"{outdir}/fig_robustness_profile.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(outdir: str = "docs") -> list[str]:
    return [fig_healing_curve(outdir), fig_attribution(outdir), fig_robustness_profile(outdir)]


if __name__ == "__main__":
    for p in make_all():
        print("wrote", p)
