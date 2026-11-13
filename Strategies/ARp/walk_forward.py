#!/usr/bin/env python
"""
Walk-forward optimization (WFO) for the ARp strategy, and its live refit.

Research run (native `freqtrade` conda env, 1 core):
- every segment hyperopts the buy space on the trailing `--train-months` window and selects
  parameters (hygiene filter -> greedy clustering -> the biggest cluster's medoid, i.e. an
  epoch that was actually evaluated; nothing passes -> carry the previous choice);
- ONE continuous Freqtrade backtest (ARpWFOOS) then trades all out-of-sample periods with the
  parameters switched at each boundary, so positions carry over exactly as in the dry-run bot;
- the report uses an hourly marked-to-market equity curve and ends in ADOPT or REJECT.
Hyperopt must run with --analyze-per-epoch: ARp computes entries in populate_indicators.
Hyperopts are cached per training window under a fingerprint of strategy/loss source and trading
config (grids with other step sizes reuse them; code changes never reuse stale epochs). A run
directory refuses to continue under other arguments or another fingerprint.
Ponytail: stored history up to --end is assumed immutable; only its coverage is checked.

Live (`--phase live`, Docker service wfo-refit, hourly): at each new period boundary of the grid
in deployed.json (written by apply_best_wfo.py) download data, refit the latest window and
atomically replace ARp.json; the dry-run bot hot-reloads it.

  python walk_forward.py --run-id wf2_T12_S1 --train-months 12 --step-months 1
  ... --max-segments 2 --epochs 30        # smoke run
  ... --phase report                      # rebuild the report from existing artifacts
  python walk_forward.py --phase live [--dry-run]
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
USER_DATA = os.path.join(PROJECT_ROOT, "user_data")
CONFIG = os.path.join(USER_DATA, "config.json")
STRATEGY_DIR = os.path.join(USER_DATA, "strategies")
ARP_JSON = os.path.join(STRATEGY_DIR, "ARp.json")
HYPEROPT_RESULTS_DIR = os.path.join(USER_DATA, "hyperopt_results")
WF_ROOT = os.path.join(USER_DATA, "walk_forward")
CACHE_ROOT = os.path.join(WF_ROOT, "_hyperopt_cache")
LIVE_DIR = os.path.join(WF_ROOT, "live")
DEPLOYED = os.path.join(WF_ROOT, "deployed.json")
FUTURES_DIR = os.path.join(USER_DATA, "data", "binance", "futures")
STORE = os.path.join(USER_DATA, "data", "custom", "arp", "BTC_USDT-1h.feather")
# Strategy files copied next to each other for isolated runs, plus the hyperopt loss: any change
# to these (or to CONFIG_KEYS) changes results, hence the fingerprint.
STRATEGY_FILES = [os.path.join(STRATEGY_DIR, "ARp.py"),
                  os.path.join(STRATEGY_DIR, "binance_kline_provider.py"),
                  os.path.join(STRATEGY_DIR, "wf_oos", "ARpWFOOS.py")]
LOSS_FILE = os.path.join(USER_DATA, "hyperopts", "BestHyperOptLoss.py")
CONFIG_KEYS = ["max_open_trades", "stake_currency", "stake_amount", "tradable_balance_ratio",
               "amount_reserve_percent", "available_capital", "dry_run_wallet", "fee",
               "trading_mode", "margin_mode", "entry_pricing", "exit_pricing"]

PARAM_KEYS = ["window_train_days", "quantile_thres", "nb_lags",
              "stop_loss_pc", "tp_pc", "trailing_faction"]
# ARp's hyperopt search ranges (check_arp.py asserts they match the strategy).
PARAM_RANGES = {"window_train_days": (7, 730), "quantile_thres": (0.75, 0.999),
                "nb_lags": (3, 16), "stop_loss_pc": (0.05, 0.20), "tp_pc": (0.01, 0.20),
                "trailing_faction": (0.01, 0.80)}
INT_KEYS = {"window_train_days", "nb_lags"}
STARTUP_CANDLES = 750  # ARp.startup_candle_count

# Hygiene filter and clustering knobs — pre-registered.
# The trade-count bar scales with the training window so the RATE required is constant across
# grids (20 trades per 12 months). A fixed absolute count would make short training windows
# select 'flat' as an artifact of the window length rather than as a finding about the market.
MIN_TRADES_PER_12M = 20
MIN_PF = 1.2
MAX_DD = 0.35
CLUSTER_POOL = 45          # cluster at most this many best filtered epochs
CLUSTER_THRESH = 0.55      # max normalized L2 distance to join a cluster

# Pre-registered adoption criteria for the continuous OOS result.
ADOPT_MIN_PROFIT = 0.0
ADOPT_MIN_PF = 1.15
ADOPT_MIN_POS_SEGMENTS = 0.50
ADOPT_MAX_DD = 0.35


def log(msg: str) -> None:
    print(f"[wf {datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def add_months(d: date, months: int) -> date:
    y, m = divmod((d.year * 12 + d.month - 1) + months, 12)
    return date(y, m + 1, min(d.day, 28))


def fmt(d: date) -> str:
    return d.strftime("%Y%m%d")


def iso(d: date) -> str:
    return pd.Timestamp(d, tz="UTC").isoformat()


def build_segments(start: date, end: date, train_months: int, step_months: int):
    """Rolling (train_start, train_end, oos_start, oos_end) tuples; OOS = next step."""
    segs = []
    i = 0
    while True:
        train_start = add_months(start, step_months * i)
        train_end = add_months(train_start, train_months)
        oos_start = train_end
        oos_end = min(add_months(oos_start, step_months), end)
        if oos_start >= end:
            break
        segs.append({"idx": i + 1, "train_start": train_start, "train_end": train_end,
                     "oos_start": oos_start, "oos_end": oos_end})
        i += 1
    return segs


def min_trades_for(train_months: int) -> int:
    return max(5, round(MIN_TRADES_PER_12M * train_months / 12))


def fingerprint() -> str:
    """Hash of everything copied into isolated runs (strategy, provider, OOS replay), the
    loss and the trading config; results cached or reported under it must come from it."""
    digest = hashlib.sha256()
    for path in STRATEGY_FILES + [LOSS_FILE]:
        digest.update(Path(path).read_bytes())
    cfg = json.loads(Path(CONFIG).read_text(encoding="utf-8-sig"))
    trading = {k: cfg.get(k) for k in CONFIG_KEYS}
    trading["pairs"] = cfg["exchange"]["pair_whitelist"]
    digest.update(json.dumps(trading, sort_keys=True).encode())
    return digest.hexdigest()[:16]


def require_fingerprint(fp: str) -> None:
    """Copies are made when a step starts, not when the run starts: refuse mixed versions."""
    if fingerprint() != fp:
        sys.exit("strategy/loss/config changed since this run started; start a new --run-id")


def check_coverage(first: date, last: date) -> None:
    """Refuse periods the stored data cannot back; Freqtrade only warns (e.g. missing funding).

    The custom store only has to reach Freqtrade's startup candles: ARp merges both feeds.
    """
    t0, t1, hour = pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC"), pd.Timedelta(hours=1)
    startup = t0 - STARTUP_CANDLES * hour
    need = {
        STORE: (t0 - pd.Timedelta(days=PARAM_RANGES["window_train_days"][1] + 2), startup),
        os.path.join(FUTURES_DIR, "BTC_USDT_USDT-1h-futures.feather"): (startup, t1 - hour),
        os.path.join(FUTURES_DIR, "BTC_USDT_USDT-8h-funding_rate.feather"): (t0, t1 - 8 * hour),
        os.path.join(FUTURES_DIR, "BTC_USDT_USDT-8h-mark.feather"): (t0, t1 - 8 * hour),
    }
    gaps = []
    for path, (lo, hi) in need.items():
        dates = (pd.to_datetime(pd.read_feather(path, columns=["date"])["date"], utc=True)
                 if os.path.exists(path) else pd.Series(dtype="datetime64[ns, UTC]"))
        if dates.empty or dates.min() > lo or dates.max() < hi:
            span = f"{dates.min()} -> {dates.max()}" if not dates.empty else "missing"
            gaps.append(f"{os.path.basename(path)}: need {lo} -> {hi}, have {span}")
    if gaps:
        sys.exit("insufficient stored data (download it first):\n  " + "\n  ".join(gaps))


def params_payload(cls: str, params: dict) -> dict:
    return {
        "strategy_name": cls,
        "params": {
            "roi": {"0": 5000},
            "stoploss": {"stoploss": -float(params["stop_loss_pc"])},
            "trailing": {"trailing_stop": False, "trailing_stop_positive": None,
                         "trailing_stop_positive_offset": 0.0,
                         "trailing_only_offset_is_reached": False},
            "max_open_trades": {"max_open_trades": 1},
            "buy": {k: params[k] for k in PARAM_KEYS},
            "sell": {},
            "protection": {},
        },
        "ft_stratparam_v": 1,
        "export_time": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}.000000+00:00",
    }


def write_json_atomic(path: str, payload) -> None:
    """Readers (the dry-run bot hot-reloading ARp.json) only ever see a complete file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def current_params() -> dict:
    return json.loads(Path(ARP_JSON).read_text(encoding="utf-8-sig"))["params"]["buy"]


def make_strategy_copy(strat_dir: str, cls: str) -> None:
    """Isolated strategy dir: renamed class + its params JSON + kline provider, so Freqtrade's
    auto-export of the best epoch can never touch production files."""
    os.makedirs(strat_dir, exist_ok=True)
    shutil.copy(STRATEGY_FILES[1], strat_dir)
    code = Path(STRATEGY_FILES[0]).read_text(encoding="utf-8-sig")
    Path(strat_dir, f"{cls}.py").write_text(
        code.replace("class ARp(IStrategy)", f"class {cls}(IStrategy)"), encoding="utf-8")
    write_json_atomic(os.path.join(strat_dir, f"{cls}.json"), params_payload(cls, current_params()))


def freqtrade_cmd(python_exe: str, command: str, *args: str) -> list:
    return [python_exe, "-m", "freqtrade", command, "--config", CONFIG, "--userdir", USER_DATA,
            *args]


def run_logged(cmd: list, log_path: str, attempts: int = 5, backoff: int = 60) -> None:
    """
    Run a freqtrade subprocess, retrying on failure.

    freqtrade loads exchange markets at startup even for offline backtests, so a transient
    network blip ("Could not load markets") kills the process. Without retries a single blip
    aborts an entire multi-day grid -- which is exactly what happened on 2026-08-17, taking
    out wf_4_1 at segment 36 and wf_6_1 at segment 1.
    """
    # Native Windows: keep the broken global user site-packages out. The Docker image installs
    # its extra packages into the user site, so leave it alone there.
    env = dict(os.environ, PYTHONNOUSERSITE="1") if os.name == "nt" else None
    for attempt in range(1, attempts + 1):
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {datetime.now()} :: attempt {attempt} :: {' '.join(cmd)}\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc == 0:
            return
        if attempt == attempts:
            raise RuntimeError(f"command failed {attempts}x (rc={rc}): {' '.join(cmd)}")
        log(f"  subprocess failed (rc={rc}); retry {attempt}/{attempts - 1} in {backoff}s")
        time.sleep(backoff)


def parse_fthypt(path: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            m = ep.get("results_metrics", {})
            p = ep.get("params_dict", {})
            pf = m.get("profit_factor")
            # Freqtrade reports PF 0.0 when no trade lost; that is the best case, not the worst.
            if m.get("losses") == 0 and (m.get("profit_total") or 0) > 0:
                pf = float("inf")
            rows.append({
                "loss": ep.get("loss"),
                "trades": m.get("total_trades"),
                "profit_total": m.get("profit_total"),
                "profit_factor": pf,
                "max_dd_account": m.get("max_drawdown_account"),
                **{k: p.get(k) for k in PARAM_KEYS},
            })
    return pd.DataFrame(rows).dropna(subset=["loss"])


def select_params(df: pd.DataFrame, min_trades: int):
    """Filter epochs, greedily cluster the best ones, return the biggest cluster's medoid."""
    ok = df[(df["trades"] >= min_trades) & (df["profit_factor"] >= MIN_PF)
            & (df["max_dd_account"] <= MAX_DD) & (df["profit_total"] > 0)].copy()
    if ok.empty:
        return None, 0
    ok = ok.nsmallest(CLUSTER_POOL, "loss").reset_index(drop=True)
    feats = np.column_stack([ok[k].to_numpy(dtype=float) / (hi - lo)
                             for k, (lo, hi) in PARAM_RANGES.items()])
    labels = -np.ones(len(ok), dtype=int)
    n = 0
    for i in range(len(ok)):
        if labels[i] >= 0:
            continue
        labels[i] = n
        for j in range(i + 1, len(ok)):
            if labels[j] < 0 and np.linalg.norm(feats[i] - feats[j]) <= CLUSTER_THRESH:
                labels[j] = n
        n += 1
    ok["cluster"] = labels
    # biggest cluster; ties broken by best (lowest) loss inside the cluster
    stats = ok.groupby("cluster").agg(members=("loss", "size"), best=("loss", "min"))
    winner = stats.sort_values(["members", "best"], ascending=[False, True]).index[0]
    members = np.flatnonzero(labels == winner)
    # Medoid: the member closest to all others (ties -> lower loss). Unlike a coordinate-wise
    # median it is a parameter vector the hyperopt actually backtested and the filter accepted.
    spread = np.linalg.norm(feats[members, None] - feats[None, members], axis=2).sum(axis=1)
    best = ok.loc[members].assign(spread=spread).sort_values(["spread", "loss"]).iloc[0]
    params = {k: int(best[k]) if k in INT_KEYS else float(best[k]) for k in PARAM_KEYS}
    return params, len(members)


def window_hyperopt(train_start: date, train_end: date, *, epochs: int, base_seed: int,
                    min_trades: int, jobs: int, python: str, fp: str, log_path: str,
                    run: bool = True):
    """Hyperopt one training window, once per fingerprint; returns the cached .fthypt path.

    The seed derives from the window, so equal windows of different grids are the same run.
    With run=False only an existing cache entry is returned (None if missing).
    """
    seed = base_seed + train_start.year * 12 + train_start.month
    tag = f"{fmt(train_start)}-{fmt(train_end)}"
    path = os.path.join(CACHE_ROOT, fp, f"{tag}_e{epochs}_s{seed}_m{min_trades}.fthypt")
    if os.path.exists(path) or not run:
        return path if os.path.exists(path) else None
    require_fingerprint(fp)
    cls = f"ARpWF_{fmt(train_start)}_{fmt(train_end)}"
    strat_dir = os.path.join(CACHE_ROOT, fp, "strategies", cls)
    make_strategy_copy(strat_dir, cls)
    log(f"hyperopt {tag} ({epochs} epochs, seed {seed}, min trades {min_trades})")
    pattern = os.path.join(HYPEROPT_RESULTS_DIR, f"strategy_{cls}_*.fthypt")
    before = set(glob.glob(pattern))
    run_logged(freqtrade_cmd(
        python, "hyperopt", "--strategy", cls, "--strategy-path", strat_dir,
        "--hyperopt-loss", "BestHyperOptLoss", "--spaces", "buy", "--timeframe", "1h",
        "--timerange", tag, "--min-trades", str(min_trades), "-e", str(epochs),
        "-j", str(jobs), "--random-state", str(seed), "--analyze-per-epoch"), log_path)
    new = set(glob.glob(pattern)) - before
    if not new:
        raise RuntimeError(f"hyperopt {tag} produced no .fthypt")
    # hyperopt_results can be a separate mount (wfo-refit container): move, then swap in.
    shutil.move(max(new, key=os.path.getmtime), f"{path}.tmp")
    os.replace(f"{path}.tmp", path)
    return path


def choose(segments: list, fthypts: list, min_trades: int) -> list:
    """Per-segment parameters; nothing passes -> carry the previous choice (flat before any)."""
    schedule, prev = [], None
    for seg, path in zip(segments, fthypts):
        params, members = select_params(parse_fthypt(path), min_trades)
        source = "fit"
        if params is None:
            params, source = (prev, "carried") if prev else (None, "flat")
        prev = params
        schedule.append({
            "segment": seg["idx"],
            "train": f"{fmt(seg['train_start'])}-{fmt(seg['train_end'])}",
            "oos": f"{fmt(seg['oos_start'])}-{fmt(seg['oos_end'])}",
            "start": iso(seg["oos_start"]), "end": iso(seg["oos_end"]),
            "source": source, "members": members, "params": params,
        })
    return schedule


def evaluate(run_dir: str, schedule: list, fp: str, python: str, log_path: str) -> None:
    """One continuous OOS backtest with the parameters switched at each boundary."""
    require_fingerprint(fp)
    oos_dir = os.path.join(run_dir, "oos")
    sched_path = os.path.join(oos_dir, "wf_schedule.json")
    text = json.dumps(schedule, indent=2)
    if (glob.glob(os.path.join(oos_dir, "*.zip")) and os.path.exists(sched_path)
            and Path(sched_path).read_text(encoding="utf-8") == text):
        log("OOS backtest already done for this schedule")
        return
    shutil.rmtree(oos_dir, ignore_errors=True)
    os.makedirs(oos_dir)
    for path in STRATEGY_FILES:
        shutil.copy(path, oos_dir)
    Path(sched_path).write_text(text, encoding="utf-8")
    timerange = f"{schedule[0]['oos'].split('-')[0]}-{schedule[-1]['oos'].split('-')[1]}"
    log(f"OOS backtest {timerange} over {len(schedule)} periods")
    run_logged(freqtrade_cmd(
        python, "backtesting", "--strategy", "ARpWFOOS", "--strategy-path", oos_dir,
        "--timeframe", "1h", "--timerange", timerange, "--cache", "none", "--export", "trades",
        "--backtest-directory", oos_dir), log_path)


def mtm_equity(trades: pd.DataFrame, closes: pd.Series, wallet: float) -> pd.Series:
    """Hourly account value: wallet + closed P&L + the open trade marked at the hourly close.

    `closes` is indexed by candle close time. Long 1x, one position at a time (ARp's setup).
    Ponytail: closes only (no intrabar lows); the open trade's funding is booked at its exit.
    """
    equity = pd.Series(float(wallet), index=closes.index)
    for t in trades.itertuples():
        opened, closed = pd.Timestamp(t.open_date), pd.Timestamp(t.close_date)
        held = (closes.index > opened) & (closes.index < closed)
        equity[held] += t.amount * (closes[held] - t.open_rate) - t.amount * t.open_rate * t.fee_open
        equity[closes.index >= closed] += t.profit_abs
    return equity


def report(run_dir: str, run_id: str, manifest: dict) -> None:
    """Rebuild the report from the OOS backtest; writes only report files."""
    oos_dir = os.path.join(run_dir, "oos")
    zips = sorted(glob.glob(os.path.join(oos_dir, "*.zip")))
    sched_path = os.path.join(oos_dir, "wf_schedule.json")
    if not zips or not os.path.exists(sched_path):
        sys.exit(f"{run_dir}: no OOS backtest yet; run --phase evaluate")
    schedule = json.loads(Path(sched_path).read_text(encoding="utf-8"))
    with zipfile.ZipFile(zips[-1]) as zf:
        name = next(n for n in zf.namelist()
                    if n.endswith(".json") and not n.endswith(("_config.json", ".meta.json")))
        stats = next(iter(json.loads(zf.read(name))["strategy"].values()))
    trades = pd.DataFrame(stats["trades"])
    wallet = float(stats["starting_balance"])
    t0, t1, hour = pd.Timestamp(schedule[0]["start"]), pd.Timestamp(schedule[-1]["end"]), pd.Timedelta(hours=1)
    candles = pd.read_feather(os.path.join(FUTURES_DIR, "BTC_USDT_USDT-1h-futures.feather"),
                              columns=["date", "close"])
    candles["date"] = pd.to_datetime(candles["date"], utc=True)
    candles = candles[(candles["date"] >= t0 - hour) & (candles["date"] <= t1)]
    equity = mtm_equity(trades, pd.Series(candles["close"].to_numpy(), index=candles["date"] + hour), wallet)
    if abs(equity.iloc[-1] / wallet - 1 - stats["profit_total"]) > 1e-6:
        raise RuntimeError("marked-to-market equity disagrees with Freqtrade's profit_total")

    opened = pd.to_datetime(trades["open_date"], utc=True) if len(trades) else pd.Series(dtype="datetime64[ns, UTC]")
    rows = []
    for seg in schedule:
        start, end = pd.Timestamp(seg["start"]), pd.Timestamp(seg["end"])
        rows.append({"segment": seg["segment"], "train": seg["train"], "oos": seg["oos"],
                     "source": seg["source"], **(seg["params"] or {}),
                     "trades_opened": int(((opened >= start) & (opened < end)).sum()),
                     "mtm_return": equity.asof(end) / equity.asof(start) - 1})
    rep = pd.DataFrame(rows)
    pnl = trades.get("profit_abs", pd.Series(dtype=float))
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)
    total = float(equity.iloc[-1] / wallet - 1)
    pos_share = float((rep["mtm_return"] > 0).mean())
    max_dd = float((1 - equity / equity.cummax()).max())
    force_exits = int((trades.get("exit_reason", pd.Series(dtype=str)) == "force_exit").sum())
    verdict = (total > ADOPT_MIN_PROFIT and pf >= ADOPT_MIN_PF
               and pos_share >= ADOPT_MIN_POS_SEGMENTS and max_dd <= ADOPT_MAX_DD)
    n_all = len(build_segments(datetime.strptime(manifest["start"], "%Y%m%d").date(),
                               datetime.strptime(manifest["end"], "%Y%m%d").date(),
                               manifest["train_months"], manifest["step_months"]))
    summary = {"run_id": run_id, "complete": len(schedule) == n_all,
               "train_months": manifest["train_months"], "step_months": manifest["step_months"],
               "oos_start": schedule[0]["start"], "oos_end": schedule[-1]["end"],
               "fingerprint": manifest["fingerprint"], "total": total, "profit_factor": pf,
               "pos_share": pos_share, "mtm_max_dd": max_dd, "trades": len(trades),
               "force_exits": force_exits, "verdict": "ADOPT" if verdict else "REJECT"}

    rep.to_csv(os.path.join(run_dir, "segments.csv"), index=False)
    equity.rename("equity").to_csv(os.path.join(run_dir, "equity.csv"), index_label="date")
    write_json_atomic(os.path.join(run_dir, "report.json"), summary)
    lines = [
        "# ARp walk-forward report",
        "",
        f"- run: `{run_id}`  |  grid: {manifest['train_months']}m train / "
        f"{manifest['step_months']}m OOS  |  epochs/window: {manifest['epochs']}  |  "
        f"periods: {len(rep)} of {n_all}",
        f"- continuous OOS backtest: {t0:%Y-%m-%d} -> {t1:%Y-%m-%d}, {len(trades)} trades, "
        f"{force_exits} force-closed at the end",
        "",
        "## Periods",
        "",
        rep.to_markdown(index=False),
        "",
        "## OOS result (marked to market hourly)",
        "",
        f"- total profit: **{total:+.2%}**  (criterion: > {ADOPT_MIN_PROFIT:.0%})",
        f"- trade profit factor: **{pf:.2f}**  (criterion: >= {ADOPT_MIN_PF})",
        f"- periods profitable: **{pos_share:.0%}**  (criterion: >= {ADOPT_MIN_POS_SEGMENTS:.0%})",
        f"- max drawdown: **{max_dd:.2%}**  (criterion: <= {ADOPT_MAX_DD:.0%})",
        "",
        f"## VERDICT: **{summary['verdict']}** (pre-registered criteria)",
        "",
    ]
    Path(run_dir, "report.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"{run_id}: total={total:+.2%} pf={pf:.2f} pos={pos_share:.0%} dd={max_dd:.2%} "
        f"-> {summary['verdict']} ({'complete' if summary['complete'] else 'partial'})")


def check_manifest(run_dir: str, manifest: dict) -> None:
    """A run directory only ever holds results of one argument set and code/config version."""
    path = os.path.join(run_dir, "manifest.json")
    if os.path.exists(path):
        old = json.loads(Path(path).read_text(encoding="utf-8"))
        if old != manifest:
            sys.exit(f"{run_dir} holds results for {old}\nthis call is {manifest}\n"
                     "Use a new --run-id.")
        return
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        sys.exit(f"{run_dir} has results but no manifest (older driver). Use a new --run-id.")
    os.makedirs(run_dir, exist_ok=True)
    write_json_atomic(path, manifest)


def carried_params(grid_dir: str, deployed: dict) -> dict:
    """No epoch passed: keep the grid's latest choice (live record, else its OOS schedule)."""
    records = sorted(glob.glob(os.path.join(grid_dir, "*.json")))
    if records:
        return json.loads(Path(records[-1]).read_text(encoding="utf-8"))["params"]
    sched = os.path.join(WF_ROOT, deployed["run_id"], "oos", "wf_schedule.json")
    if os.path.exists(sched):
        chosen = [s["params"] for s in json.loads(Path(sched).read_text(encoding="utf-8")) if s["params"]]
        if chosen:
            return chosen[-1]
    return current_params()


def live_refit(args) -> None:
    """One check of the deployed grid: refit and replace ARp.json once per new period."""
    if not os.path.exists(DEPLOYED):
        log("no deployed grid (run apply_best_wfo.py); idle")
        return
    dep = json.loads(Path(DEPLOYED).read_text(encoding="utf-8"))
    t, s = dep["train_months"], dep["step_months"]
    now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)  # last hourly candle is complete
    segs = build_segments(datetime.strptime(dep["start"], "%Y%m%d").date(),
                          now.date() + timedelta(days=1), t, s)
    if not segs:
        log("first period boundary not reached yet; idle")
        return
    seg = segs[-1]
    grid_dir = os.path.join(LIVE_DIR, f"T{t}_S{s}")
    record = os.path.join(grid_dir, f"{fmt(seg['oos_start'])}.json")
    if os.path.exists(record):
        log(f"T{t}_S{s}: period {fmt(seg['oos_start'])} already applied")
        return
    os.makedirs(grid_dir, exist_ok=True)
    log_path = os.path.join(LIVE_DIR, "refit.log")
    log(f"T{t}_S{s}: new period {fmt(seg['oos_start'])}; downloading data")
    run_logged(freqtrade_cmd(args.python, "download-data", "--timeframes", "1h",
                             "--trading-mode", "futures", "--timerange",
                             f"{fmt(seg['train_start'] - timedelta(days=35))}-"), log_path)
    check_coverage(seg["train_start"], seg["oos_start"])
    min_trades = min_trades_for(t)
    fthypt = window_hyperopt(seg["train_start"], seg["train_end"], epochs=dep["epochs"],
                             base_seed=dep["base_seed"], min_trades=min_trades, jobs=args.jobs,
                             python=args.python, fp=fingerprint(), log_path=log_path)
    params, members = select_params(parse_fthypt(fthypt), min_trades)
    source = "fit"
    if params is None:
        params, source = carried_params(grid_dir, dep), "carried"
    rec = {"period_start": iso(seg["oos_start"]), "train": f"{fmt(seg['train_start'])}-{fmt(seg['train_end'])}",
           "source": source, "members": members, "params": params,
           "applied_at": pd.Timestamp.now(tz="UTC").isoformat()}
    if args.dry_run:
        log(f"--dry-run, not applied: {rec}")
        return
    write_json_atomic(ARP_JSON, params_payload("ARp", params))
    write_json_atomic(record, rec)
    log(f"applied to {ARP_JSON}: {rec}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ARp walk-forward optimization")
    ap.add_argument("--run-id", help="research run directory (required except --phase live)")
    ap.add_argument("--start", default="20220101")
    ap.add_argument("--end", default="20260927")
    ap.add_argument("--train-months", type=int, default=12)
    ap.add_argument("--step-months", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--max-segments", type=int, help="only the first N segments (smoke runs)")
    ap.add_argument("--phase", default="all", choices=["all", "hyperopt", "evaluate", "report", "live"])
    ap.add_argument("--dry-run", action="store_true", help="live: refit but do not write ARp.json")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    if args.phase == "live":
        return live_refit(args)
    if not args.run_id:
        ap.error("--run-id is required")

    run_dir = os.path.join(WF_ROOT, args.run_id)
    if args.phase == "report":
        manifest_path = os.path.join(run_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            sys.exit(f"{run_dir}: no manifest.json")
        return report(run_dir, args.run_id, json.loads(Path(manifest_path).read_text(encoding="utf-8")))

    start = datetime.strptime(args.start, "%Y%m%d").date()
    end = datetime.strptime(args.end, "%Y%m%d").date()
    segments = build_segments(start, end, args.train_months, args.step_months)[:args.max_segments]
    manifest = {"fingerprint": fingerprint(), "start": args.start, "end": args.end,
                "train_months": args.train_months, "step_months": args.step_months,
                "epochs": args.epochs, "base_seed": args.base_seed}
    check_coverage(segments[0]["train_start"], segments[-1]["oos_end"])
    check_manifest(run_dir, manifest)
    log_path = os.path.join(run_dir, "driver.log")
    min_trades = min_trades_for(args.train_months)
    log(f"run {args.run_id}: {len(segments)} periods ({args.train_months}m train / "
        f"{args.step_months}m OOS, min_trades={min_trades}), dir {run_dir}")

    fthypts = [window_hyperopt(seg["train_start"], seg["train_end"], epochs=args.epochs,
                               base_seed=args.base_seed, min_trades=min_trades, jobs=args.jobs,
                               python=args.python, fp=manifest["fingerprint"], log_path=log_path,
                               run=args.phase != "evaluate")
               for seg in segments]
    if args.phase == "hyperopt":
        return
    missing = [seg["idx"] for seg, path in zip(segments, fthypts) if path is None]
    if missing:
        sys.exit(f"hyperopt missing for segments {missing}; run --phase hyperopt")
    evaluate(run_dir, choose(segments, fthypts, min_trades), manifest["fingerprint"], args.python,
             log_path)
    if args.phase == "all":
        report(run_dir, args.run_id, manifest)


if __name__ == "__main__":
    main()
