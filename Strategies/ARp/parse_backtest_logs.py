#!/usr/bin/env python3
"""Legacy ASCII-table log scanner for the hard-coded backtest_logs_15m directory.

No path arguments, JSON or ZIP support. Current Freqtrade Unicode tables may not
match these regexes; use native exported results for the current strategy audit.
"""
import os
import re

TIMEFRAME = "15m"
FOLDER = f"backtest_logs_{TIMEFRAME}"
PRINT_ALL_LOG_RESULTS = False
MIN_NB_TRADES = 25  # Only consider logs with at least this many trades

# ANSI color codes
GREEN = '\033[32m'
RED = '\033[31m'
RESET = '\033[0m'

def safe(value, formatter=lambda x: x):
    """Return formatted value if not None, else 'N/A'."""
    return formatter(value) if value is not None else 'N/A'

def parse_strategy_summary(content):
    """
    Extract a legacy ASCII STRATEGY SUMMARY row (not the current Unicode layout).
    Example row:
      |     CME |     36 |   -0.30 | -192.2  |  -19.22 | 2 days, |     22 | 426.334 |
    """
    lines = content.splitlines()
    table_lines = []
    in_table = False
    for line in lines:
        if "STRATEGY SUMMARY" in line:
            in_table = True
            continue
        if in_table:
            if line.strip().startswith("+") and table_lines:
                break
            if line.strip().startswith("|"):
                table_lines.append(line.strip())
    if not table_lines:
        return None

    table_block = " ".join(table_lines)
    pattern = re.compile(
        r"\|\s*(?P<strategy>\S+)\s*\|"
        r"\s*(?P<trades>\d+)\s*\|"
        r"\s*[-+]?[0-9]*\.?[0-9]+\s*\|"
        r"\s*(?P<total_profit>[-+]?[0-9]*\.?[0-9]+)[^|]*\|"
        r"[^|]+\|"
        r"[^|]+\|"
        r"\s*(?P<win_count>\d+)\s*\|"
        r"\s*(?P<drawdown>[-+]?[0-9]*\.?[0-9]+)"
    )
    match = pattern.search(table_block)
    if match:
        trades = int(match.group("trades"))
        win_count = int(match.group("win_count"))
        win_rate = round((win_count / trades) * 100, 1) if trades > 0 else None
        return {
            "strategy": match.group("strategy"),
            "trades": trades,
            "total_profit": float(match.group("total_profit")),
            "win_count": win_count,
            "drawdown_usdt": float(match.group("drawdown")),
            "win_rate": win_rate,
        }
    return None

def extract_value(content, pattern, cast):
    m = re.search(pattern, content)
    return cast(m.group(1)) if m else None

def parse_summary_metrics(content):
    """
    Parse the SUMMARY METRICS block to extract key metrics including Sharpe ratio.
    """
    patterns = {
        "trades": r"Total/Daily Avg Trades\s*\|\s*(\d+)\s*/",
        "total_profit": r"Absolute profit\s*\|\s*([-+]?[0-9]*\.?[0-9]+)\s*USDT",
        "profit_percent": r"Total profit %\s*\|\s*([-+]?[0-9]*\.?[0-9]+)%",
        "underwater_percent": r"Max % of account underwater\s*\|\s*([-+]?[0-9]*\.?[0-9]+)%",
        "drawdown_usdt": r"Absolute Drawdown\s*\|\s*([-+]?[0-9]*\.?[0-9]+)\s*USDT",
        "sharpe": r"Sharpe\s*\|\s*([-+]?[0-9]*\.?[0-9]+)",
        "calmar": r"Calmar\s*\|\s*([-+]?[0-9]*\.?[0-9]+)",
    }
    metrics = {}
    for key, pat in patterns.items():
        caster = int if key == "trades" else float
        metrics[key] = extract_value(content, pat, caster)
    return metrics

def extract_params_from_filename(filename):
    """
    Extract parameters from the filename.
    Example:
      backtest_20250212_144534_quantile_thres-0.97_nb_lags-8_roi_t1-708_roi_t2-568_roi_t3-402_roi_p1-0.064_roi_p2-0.072.log
    """
    basename = os.path.basename(filename)
    if basename.startswith("backtest_"):
        basename = basename[len("backtest_"):]
    if basename.endswith(".log"):
        basename = basename[:-len(".log")]

    parts = basename.split("_")
    if len(parts) >= 2 and re.match(r'^\d{8}$', parts[0]) and re.match(r'^\d{6}$', parts[1]):
        parts = parts[2:]

    params = {}
    prefix = []
    for part in parts:
        if "-" in part:
            name, value = part.split("-", 1)
            param_name = "_".join(prefix + [name]) if prefix else name
            params[param_name] = value
            prefix = []
        else:
            prefix.append(part)
    return params

def color_number(number, is_profit=True):
    """
    Format a number with color:
      - Profits in green
      - Drawdowns/losses in red
    """
    if number is None:
        return 'N/A'
    color = GREEN if (is_profit and number >= 0) else RED
    return f"{color}{number:.2f}%{RESET}"

def parse_log_file(log_file):
    """
    Parse a log file, returning a dictionary with key metrics.
    """
    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    metrics = parse_summary_metrics(content)
    strat = parse_strategy_summary(content)
    trades = metrics.get("trades") or (strat.get("trades") if strat else None)
    profit_percent = metrics.get("profit_percent")
    underwater_percent = metrics.get("underwater_percent")
    ratio = None
    if profit_percent is not None and underwater_percent not in (None, 0):
        loss_decimal = underwater_percent / 100.0
        breakeven_gain = (1.0 / (1.0 - loss_decimal) - 1.0) * 100.0
        ratio = profit_percent / breakeven_gain

    return {
        "file": log_file,
        "trades": trades,
        "total_profit": metrics.get("total_profit"),
        "drawdown_usdt": metrics.get("drawdown_usdt"),
        "profit_percent": profit_percent,
        "underwater_percent": underwater_percent,
        "win_rate": strat.get("win_rate") if strat else None,
        "profit_drawdown_ratio": ratio,
        "sharpe": metrics.get("sharpe"),
        "calmar": metrics.get("calmar"),
    }

def print_fields(result, fields):
    """Print each field using the provided formatter."""
    for label, key, formatter in fields:
        print(f"  {label:30}: {safe(result.get(key), formatter)}")

def print_params(filename):
    params = extract_params_from_filename(filename)
    if params:
        print("  Parameters:")
        for key, value in params.items():
            print(f"    {key:30}: {value}")

def print_best_log(header, result, fields):
    print(header)
    if result:
        print(f"File: {os.path.basename(result['file'])}")
        print_fields(result, fields)
        print_params(result["file"])
    else:
        crit = header.split("by")[-1].strip(" :")
        print(f"  No valid log found based on {crit}.")

def get_best(results, key):
    """Return the log with the best (maximum) value for the given key."""
    valid = [r for r in results if r.get(key) is not None]
    return max(valid, key=lambda r: r[key]) if valid else None

def main():
    if not os.path.isdir(FOLDER):
        print(f"Folder '{FOLDER}' not found.")
        return

    log_files = [os.path.join(FOLDER, f) for f in os.listdir(FOLDER) if f.lower().endswith(".log")]
    if not log_files:
        print(f"No log files found in the '{FOLDER}' folder.")
        return

    results = [parse_log_file(log_file) for log_file in log_files]
    # Filter out results that don't meet the minimum number of trades.
    results = [r for r in results if r.get("trades") is not None and r["trades"] >= MIN_NB_TRADES]
    if not results:
        print(f"No log files with at least {MIN_NB_TRADES} trades found.")
        return

    print("Backtest Summary Results:")
    print("-" * 70)
    if PRINT_ALL_LOG_RESULTS:
        all_fields = [
            ("Number of trades", "trades", int),
            ("Total profit (USDT)", "total_profit", float),
            ("Total profit (%)", "profit_percent", color_number),
            ("Max drawdown (USDT)", "drawdown_usdt", float),
            ("Max drawdown (%)", "underwater_percent", lambda x: color_number(x, False)),
            ("Win rate (%)", "win_rate", int),
            ("Sharpe ratio", "sharpe", float),
            ("Calmar ratio", "calmar", float),
            ("Profit / Breakeven Drawdown Ratio", "profit_drawdown_ratio", lambda x: round(x, 2)),
        ]
        for res in results:
            print(f"File: {os.path.basename(res['file'])}")
            print_fields(res, all_fields)
            print("-" * 70)

    # Define best log configurations as (Description, key, fields) tuples.
    best_logs = [
        ("Total Profit %", "profit_percent", [
            ("Total profit (%)", "profit_percent", color_number),
            ("Max drawdown (%)", "underwater_percent", lambda x: color_number(x, False)),
            ("Number of trades", "trades", int),
            ("Win rate (%)", "win_rate", int),
            ("Sharpe ratio", "sharpe", float),
        ]),
        ("Profit/Drawdown Ratio", "profit_drawdown_ratio", [
            ("Profit / Breakeven Drawdown Ratio", "profit_drawdown_ratio", lambda x: round(x, 2)),
            ("Total profit (%)", "profit_percent", color_number),
            ("Max drawdown (%)", "underwater_percent", lambda x: color_number(x, False)),
            ("Number of trades", "trades", int),
            ("Win rate (%)", "win_rate", int),
            ("Sharpe ratio", "sharpe", float),
        ]),
        ("Sharpe Ratio", "sharpe", [
            ("Sharpe ratio", "sharpe", float),
            ("Total profit (%)", "profit_percent", color_number),
            ("Max drawdown (%)", "underwater_percent", lambda x: color_number(x, False)),
            ("Number of trades", "trades", int),
            ("Win rate (%)", "win_rate", int),
        ]),
    ]

    for description, key, fields in best_logs:
        best = get_best(results, key)
        print_best_log(f"\nBest Log by {description}:", best, fields)

    print(f"\nTotal log files processed: {len(log_files)}\n")

if __name__ == "__main__":
    main()
