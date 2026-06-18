"""Summarize RL results from run.sh by trajectory similarity to the original.

Compares the pure-RL methods on a single axis: how closely each policy's
closed-loop rollout reproduces the original recorded trajectory (mean joint
angle error in degrees; lower = more similar). Two result formats are read:

  * IRPO / BC      -> ``<method>/eval/per_file_metrics.csv`` column
                      ``rollout_joint_mae_deg`` (one value per validation file).
  * simple PPO     -> ``<method>/ppo_results.json`` field ``per_demo[].ppo.track_mae``
                      (one value per reproduced demo).

Both are closed-loop track MAE vs the original trajectory, so they line up in
one table. (Note: PPO reproduces and is scored on the same demos it trains on,
so its numbers are a best-case per-demo fit, not held-out generalization.)

Usage:
    python scripts/summarize_results.py                  # scan outputs/
    python scripts/summarize_results.py --tol-deg 30     # similarity tolerance
    python scripts/summarize_results.py --detail         # + best/worst trajectories
    python scripts/summarize_results.py --json out.json  # machine-readable dump
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
from pathlib import Path


ORDER_HINTS = ["ppo", "bc", "irpo"]  # baseline(s) first, improved method last

MAE_COL = "rollout_joint_mae_deg"          # whole-trajectory similarity to original
FINAL_COL = "rollout_final_joint_mae_deg"  # endpoint similarity
TF_COL = "teacher_forced_joint_mae_deg"    # one-step (open-loop) similarity


SCENARIO_RANK = {"openbook": 0, "heldout": 1}  # open-book columns first, held-out after


def _scenario(name: str):
    """Map an eval-dir name to a scenario tag, or None if it doesn't encode one.

    Only directories that explicitly mark the scenario (eval_openbook / eval_heldout)
    are summarized; bare 'eval' dirs from older single-scenario runs are skipped so
    stale outputs don't pollute the comparison.
    """
    # Strip the leading "eval" so "eval" itself never matches "val" (-> heldout).
    n = name.lower().removeprefix("eval_").removeprefix("eval")
    if "heldout" in n or "held" in n or "valid" in n:
        return "heldout"
    if "openbook" in n or "train" in n or "repro" in n:
        return "openbook"
    return None


def discover_columns(root: str) -> list[tuple[str, str, dict]]:
    """Return [(column_label, method, data)] — one entry per (method, scenario).

    Both methods (baseline PPO and the IRPO RL policy) are scored by the SAME
    closed-loop evaluator (``eval_closed_loop_env``) and write ``ppo_results.json``,
    so the comparison reads only that format — no harness mismatch.
    """
    cols: list[tuple[str, str, dict]] = []

    # ppo_results.json carries both open-book and held-out lists for one method.
    for p in sorted(glob.glob(os.path.join(root, "**", "ppo_results.json"), recursive=True)):
        method = Path(p).parent.name
        summ = json.loads(Path(p).read_text(encoding="utf-8")).get("summary", {}).get("ppo", {})
        for scenario, key in (("openbook", "openbook_track_maes"), ("heldout", "heldout_track_maes")):
            maes = [float(v) for v in summ.get(key, [])]
            if maes:
                cols.append((f"{method}:{scenario}", method,
                             {"maes": maes, "finals": [], "tfs": [], "names": [], "_scenario": scenario}))

    def sort_key(item):
        _, method, data = item
        srank = SCENARIO_RANK.get(data["_scenario"], 9)
        mlabel = method.lower()
        for i, hint in enumerate(ORDER_HINTS):
            if mlabel.startswith(hint):
                return (srank, i, mlabel)
        return (srank, len(ORDER_HINTS), mlabel)

    cols.sort(key=sort_key)
    return cols


def load_csv_maes(path: str) -> dict:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        "maes": _col(rows, MAE_COL),
        "finals": _col(rows, FINAL_COL),
        "tfs": _col(rows, TF_COL),
        "names": [os.path.basename(r.get("file", "?")) for r in rows],
    }


def _col(rows: list[dict], col: str) -> list[float]:
    out = []
    for r in rows:
        try:
            out.append(float(r[col]))
        except (KeyError, ValueError, TypeError):
            pass
    return out


def compute_similarity(data: dict, tol_deg: float) -> dict:
    maes = data["maes"]
    n = len(maes)
    if n == 0:
        return {"n": 0, "names": data.get("names", [])}
    soft = [max(0.0, 1.0 - mae / tol_deg) for mae in maes]
    finals, tfs = data.get("finals", []), data.get("tfs", [])
    return {
        "n": n,
        "mae_mean": statistics.mean(maes),
        "mae_median": statistics.median(maes),
        "mae_p25": _pct(maes, 25),
        "mae_p75": _pct(maes, 75),
        "final_median": statistics.median(finals) if finals else None,
        "tf_median": statistics.median(tfs) if tfs else None,
        "match_rate": sum(1 for m in maes if m <= tol_deg) / n,
        "score": statistics.mean(soft),
        "maes": maes,
        "names": data.get("names", []),
    }


def _pct(values: list[float], p: float):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def deg(value) -> str:
    return "-" if value is None else f"{value:10.2f}"


def pct(value) -> str:
    return "-" if value is None else f"{value * 100:6.1f}%"


def cell(value: str, width: int) -> str:
    return str(value).rjust(width)


def build_rows(tol_deg: float):
    return [
        ("trajectories", lambda s: str(s.get("n", "-"))),
        (f"-- similarity to original (tol={tol_deg:g} deg) --", None),
        ("within tol  (match)", lambda s: pct(s.get("match_rate"))),
        ("similarity score", lambda s: pct(s.get("score"))),
        ("-- track MAE vs original (deg, lower=closer) --", None),
        ("mean", lambda s: deg(s.get("mae_mean"))),
        ("median", lambda s: deg(s.get("mae_median"))),
        ("p25-p75", lambda s: f"{deg(s.get('mae_p25')).strip()}-{deg(s.get('mae_p75')).strip()}"),
        ("final-pose median", lambda s: deg(s.get("final_median"))),
        ("teacher-forced median", lambda s: deg(s.get("tf_median"))),
    ]


def print_table(methods: list[tuple[str, dict]], tol_deg: float) -> None:
    labels = [label for label, _ in methods]
    rows = build_rows(tol_deg)
    label_w = max([len(name) for name, _ in rows] + [16])
    col_w = max([len(l) for l in labels] + [12])

    header = " " * label_w + "  " + "  ".join(cell(l, col_w) for l in labels)
    print(header)
    print("-" * len(header))
    for name, extractor in rows:
        if extractor is None:
            print(name)
            continue
        cells = []
        for _, sim in methods:
            try:
                cells.append(extractor(sim))
            except Exception:
                cells.append("-")
        print(name.ljust(label_w) + "  " + "  ".join(cell(c, col_w) for c in cells))


def print_detail(methods: list[tuple[str, dict]]) -> None:
    for label, sim in methods:
        pairs = list(zip(sim.get("maes", []), sim.get("names", [])))
        if not pairs:
            continue
        pairs.sort()
        print(f"\n=== {label}: most / least similar to original (track MAE deg) ===")
        for tag, items in (("best", pairs[:3]), ("worst", list(reversed(pairs[-3:])))):
            for mae, name in items:
                print(f"  {tag:5s} {mae:10.2f}  {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="outputs", help="Directory to scan (default: outputs).")
    parser.add_argument("--tol-deg", type=float, default=10.0,
                        help="Similarity tolerance: a trajectory counts as a match when its mean "
                             "track MAE vs the original is within this many degrees (default: 10).")
    parser.add_argument("--detail", action="store_true", help="Also list the most/least similar trajectories.")
    parser.add_argument("--json", default=None, help="Optional path to dump computed similarity metrics as JSON.")
    args = parser.parse_args()

    discovered = discover_columns(args.root)
    if not discovered:
        raise SystemExit(f"No results found under '{args.root}'. Run run.sh first.")

    methods: list[tuple[str, dict]] = []
    print(f"Scoring {len(discovered)} column(s) by trajectory similarity to the original "
          f"(tol={args.tol_deg:g} deg). 'openbook' = reproduce trained demos, 'heldout' = unseen demos:")
    for col_label, _method, data in discovered:
        sim = compute_similarity(data, args.tol_deg)
        methods.append((col_label, sim))
        print(f"  - {col_label:28s}  ({sim.get('n', 0)} trajectories)")
    print()

    print_table(methods, args.tol_deg)
    if args.detail:
        print_detail(methods)

    if args.json:
        dump = {label: {k: v for k, v in sim.items() if k not in ("maes", "names")} for label, sim in methods}
        Path(args.json).write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote similarity metrics to {args.json}")


if __name__ == "__main__":
    main()
