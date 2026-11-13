#!/usr/bin/env python
"""
Pick the walk-forward grid (training / trading period sizes) the live bot follows.

Ranks every complete run under user_data/walk_forward/ made with the current code/config
fingerprint by its marked-to-market return over the OOS window all of them share, prints the
table and writes user_data/walk_forward/deployed.json for the winner. The winner is deployed
even when its verdict is REJECT (shown). The wfo-refit container then refits at each period
boundary and replaces ARp.json, which the dry-run bot hot-reloads. Nothing else is touched:
no trades database, no container restart.

    python apply_best_wfo.py --dry-run    # ranking only, nothing written
    python apply_best_wfo.py              # write deployed.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from walk_forward import DEPLOYED, WF_ROOT, fingerprint, write_json_atomic


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="ranking only; write nothing")
    args = ap.parse_args()

    fp = fingerprint()
    reports, curves = [], {}
    for name in sorted(os.listdir(WF_ROOT)) if os.path.isdir(WF_ROOT) else []:
        run_dir = os.path.join(WF_ROOT, name)
        if name in ("_hyperopt_cache", "live") or not os.path.isdir(run_dir):
            continue
        path = os.path.join(run_dir, "report.json")
        rep = json.loads(Path(path).read_text(encoding="utf-8")) if os.path.exists(path) else None
        reason = ("no report.json (older driver or unfinished)" if rep is None
                  else "incomplete" if not rep["complete"]
                  else "made with other code/config" if rep["fingerprint"] != fp else None)
        if reason:
            print(f"skipped {name}: {reason}")
            continue
        curves[name] = pd.read_csv(os.path.join(run_dir, "equity.csv"), index_col="date",
                                   parse_dates=True)["equity"]
        reports.append(rep)
    if not reports:
        sys.exit("no complete walk-forward runs for the current code; nothing to rank")

    # Grids with longer training start trading later: compare them on the common window only.
    lo = max(c.index[0] for c in curves.values())
    hi = min(c.index[-1] for c in curves.values())
    if lo >= hi:
        sys.exit(f"runs share no OOS window ({lo} >= {hi})")
    for rep in reports:
        curve = curves[rep["run_id"]]
        rep["common_return"] = curve.asof(hi) / curve.asof(lo) - 1
    table = pd.DataFrame(reports).sort_values("common_return", ascending=False)
    print(f"\ncommon OOS window {lo} -> {hi}")
    print(table[["run_id", "train_months", "step_months", "common_return", "total",
                 "profit_factor", "pos_share", "mtm_max_dd", "trades", "verdict"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    win = table.iloc[0]
    print(f"\nwinner: {win['run_id']} ({win['train_months']}m train / {win['step_months']}m "
          f"trading), verdict {win['verdict']}"
          + ("" if win["verdict"] == "ADOPT" else " - deployed anyway (macro choice)"))
    if args.dry_run:
        print("--dry-run: nothing written")
        return
    manifest = json.loads(Path(WF_ROOT, win["run_id"], "manifest.json").read_text(encoding="utf-8"))
    deployed = {"run_id": win["run_id"], "train_months": int(win["train_months"]),
                "step_months": int(win["step_months"]), "start": manifest["start"],
                "epochs": manifest["epochs"], "base_seed": manifest["base_seed"]}
    if os.path.exists(DEPLOYED):
        print("replacing deployed grid:", json.loads(Path(DEPLOYED).read_text(encoding="utf-8"))["run_id"])
    write_json_atomic(DEPLOYED, deployed)
    print(f"wrote {DEPLOYED}: {deployed}\nThe wfo-refit container applies it at its next hourly check.")


if __name__ == "__main__":
    main()
