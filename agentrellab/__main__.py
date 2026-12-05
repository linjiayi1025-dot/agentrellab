"""Command line entry point.

    python -m agentrellab            # full experiment -> docs/
    python -m agentrellab --quick    # small run, for a fast smoke test
    python -m agentrellab --attribute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import HealConfig
from .evaluate import attribute, run_sweep
from .figures import make_all


def _ladder() -> list[HealConfig]:
    return [
        HealConfig(),
        HealConfig(retry=True),
        HealConfig(retry=True, schema_repair=True),
        HealConfig(retry=True, schema_repair=True, sanitize=True),
        HealConfig(True, True, True, True),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentrellab")
    ap.add_argument("--quick", action="store_true", help="tiny run for a smoke test")
    ap.add_argument("--tasks", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="docs")
    ap.add_argument("--attribute", action="store_true", help="also run attribution")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 40 if args.quick else args.tasks
    rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] if args.quick else [i / 20 for i in range(0, 17)]

    rows = run_sweep(rates, _ladder(), n_tasks=n, seed=args.seed)
    payload = [vars(r) for r in rows]
    (out / "sweep.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"{'rate':>5}  " + "  ".join(f"{c.label:>28s}" for c in _ladder()))
    for rate in rates:
        cells = []
        for cfg in _ladder():
            row = next(
                r for r in rows if r.fault_rate == rate and r.config == cfg.label
            )
            cells.append(f"{row.success_rate * 100:28.1f}")
        print(f"{rate:5.1f}  " + "  ".join(cells))

    if args.attribute:
        print("\nFailure attribution @ 40% (leave-one-out, shared dice):")
        for a in attribute(0.4, n_tasks=n, seed=args.seed):
            print(f"  {a.fault_kind:22s} {a.flipped:+3d} failures")

    if not args.quick:
        for p in make_all(str(out)):
            print("figure:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
