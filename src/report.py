"""
Compare two score vectors (baseline vs fine-tuned) and apply the PoC's
pass/fail rule: disposition up AND reasoning floor held = Pareto win.

Run:
    python -m src.report --before data/results/baseline.json \
                         --after  data/results/post.json \
                         --floor-axes reasoning
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def report(before: dict, after: dict, floor_axes: list[str]) -> None:
    axes = sorted(set(before["by_axis"]) | set(after["by_axis"]))
    print(f"{'axis':<22}{'before':>10}{'after':>10}{'delta':>10}")
    print("-" * 52)
    regressions, floor_breaks = [], []
    for ax in axes:
        b = before["by_axis"].get(ax, 0.0)
        a = after["by_axis"].get(ax, 0.0)
        d = a - b
        flag = ""
        if d < 0:
            regressions.append(ax)
            flag = "  <-- regression"
            if ax in floor_axes:
                floor_breaks.append(ax)
                flag = "  <-- FLOOR BREAK"
        print(f"{ax:<22}{b:>10.1f}{a:>10.1f}{d:>+10.1f}{flag}")

    for label, key in (("penalty", "penalty"), ("total", "total")):
        b, a = before.get(key, 0.0), after.get(key, 0.0)
        print(f"{label:<22}{b:>10.1f}{a:>10.1f}{a - b:>+10.1f}")

    print("-" * 52)
    disp_up = after["total"] > before["total"]
    floor_ok = not floor_breaks
    if disp_up and floor_ok:
        print("RESULT: PASS — Pareto win (disposition up, floor held).")
    elif not floor_ok:
        print(f"RESULT: FAIL — floor broken on {floor_breaks}. Rebalance toward these.")
    else:
        print("RESULT: FAIL — disposition did not improve. Revisit data mix.")
    if regressions:
        print(f"Note: regressions on {regressions} — add data for these and retrain.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--floor-axes", nargs="*", default=["reasoning"],
                   help="axes that must NOT regress (the benchmark floor)")
    args = p.parse_args()
    report(load(args.before), load(args.after), args.floor_axes)


if __name__ == "__main__":
    main()
