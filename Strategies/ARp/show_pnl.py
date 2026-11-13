#!/usr/bin/env python3
"""
Summarize closed-trade PnL from a Freqtrade SQLite database; exclude unrealized PnL.
"Return (weighted)" uses cumulative closed stakes, not the initial wallet.

Example:
  python show_pnl.py
  python show_pnl.py --db user_data/tradesv3.sqlite --limit 10
  python show_pnl.py --plain        # disable colors / rich formatting
"""
import argparse
import sqlite3
import sys
from pathlib import Path

# Emit UTF-8 so box-drawing / arrows render on modern Windows terminals instead
# of crashing the legacy cp1252 console with a UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    HAVE_RICH = True
except ImportError:  # pragma: no cover - rich is optional
    HAVE_RICH = False

DEFAULT_DB = Path("user_data/tradesv3.sqlite")


def parse_args():
    parser = argparse.ArgumentParser(description="Show PnL from tradesv3.sqlite.")
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB),
        help="Path to tradesv3.sqlite (default: user_data/tradesv3.sqlite)",
    )
    parser.add_argument("--strategy", help="Filter by strategy name.")
    parser.add_argument("--pair", help="Filter by pair (e.g. BTC/USDT:USDT).")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Show last N closed trades (0 to skip).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Disable colored/rich output (plain text only).",
    )
    return parser.parse_args()


def format_amount(value):
    if value is None:
        return "N/A"
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return text if text != "-0" else "0"


def format_money(value, currency=None):
    """Compact money string: thousands separators, up to 4 decimals, no noise."""
    if value is None:
        return "N/A"
    text = f"{round(value, 4):,.4f}".rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return f"{text} {currency}" if currency else text


def format_percent(value):
    if value is None:
        return "N/A"
    return f"{value:.2f}%"


def format_signed_percent(value):
    if value is None:
        return "N/A"
    return f"{value:+.2f}%"


def format_dt(value, date_only=False, minute=False):
    """Drop the noisy microseconds (and optionally the time) from a timestamp."""
    if not value:
        return "N/A"
    text = str(value).split(".")[0]
    if date_only:
        return text.split(" ")[0]
    return text[:16] if minute else text


def pnl_color(value):
    if value is None:
        return "yellow"
    if value > 0:
        return "green"
    if value < 0:
        return "red"
    return "white"


def compute_profit_abs(row):
    if row["realized_profit"] is not None:
        return row["realized_profit"]
    if row["close_profit_abs"] is not None:
        return row["close_profit_abs"]
    if row["close_profit"] is not None and row["stake_amount"] is not None:
        return row["close_profit"] * row["stake_amount"]
    return None


def compute_profit_pct(row):
    if row["close_profit"] is not None:
        return row["close_profit"] * 100.0
    if row["close_profit_abs"] is not None and row["stake_amount"] not in (None, 0):
        return (row["close_profit_abs"] / row["stake_amount"]) * 100.0
    return None


def fetch_trades(db_path, strategy=None, pair=None):
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    query = (
        "SELECT id, pair, strategy, is_open, close_profit, close_profit_abs, "
        "realized_profit, stake_amount, stake_currency, open_date, close_date, "
        "exit_reason "
        "FROM trades"
    )
    filters = []
    params = []
    if strategy:
        filters.append("strategy = ?")
        params.append(strategy)
    if pair:
        filters.append("pair = ?")
        params.append(pair)
    if filters:
        query += " WHERE " + " AND ".join(filters)

    cur.execute(query, params)
    rows = cur.fetchall()
    con.close()
    return rows


def summarize(trades):
    """Aggregate closed trades; weighted_pct = 100 * total PnL / cumulative stakes."""
    closed = [row for row in trades if not row["is_open"] and row["close_date"]]
    open_trades = [row for row in trades if row["is_open"]]

    trade_stats = [
        (row, compute_profit_abs(row), compute_profit_pct(row)) for row in closed
    ]
    profit_trades = [t for t in trade_stats if t[1] is not None]
    profit_values = [t[1] for t in profit_trades]
    pct_values = [t[2] for t in trade_stats if t[2] is not None]

    total_profit_abs = sum(profit_values) if profit_values else None
    stake_total = sum(
        t[0]["stake_amount"] for t in profit_trades if t[0]["stake_amount"] is not None
    )
    weighted_pct = (
        (total_profit_abs / stake_total) * 100.0
        if total_profit_abs is not None and stake_total
        else None
    )
    wins = sum(1 for p in profit_values if p > 0)
    win_rate = (wins / len(profit_values)) * 100.0 if profit_values else None
    avg_pct = sum(pct_values) / len(pct_values) if pct_values else None

    currencies = {row["stake_currency"] for row in closed if row["stake_currency"]}
    if len(currencies) == 1:
        total_currency = next(iter(currencies))
    elif len(currencies) > 1:
        total_currency = "mixed"
    else:
        total_currency = None

    close_dates = [row["close_date"] for row in closed if row["close_date"]]

    return {
        "trades": trades,
        "closed": closed,
        "open_trades": open_trades,
        "trade_stats": trade_stats,
        "profit_trades": profit_trades,
        "total_profit_abs": total_profit_abs,
        "weighted_pct": weighted_pct,
        "wins": wins,
        "n_scored": len(profit_values),
        "win_rate": win_rate,
        "avg_pct": avg_pct,
        "total_currency": total_currency,
        "date_min": min(close_dates) if close_dates else None,
        "date_max": max(close_dates) if close_dates else None,
        "best": max(profit_trades, key=lambda t: t[1]) if profit_trades else None,
        "worst": min(profit_trades, key=lambda t: t[1]) if profit_trades else None,
    }


def recent_closed(stats, limit):
    if not limit:
        return []
    dated = [t for t in stats["trade_stats"] if t[0]["close_date"]]
    dated.sort(key=lambda t: t[0]["close_date"])
    return dated[-limit:]


def filter_label(args):
    parts = []
    if args.strategy:
        parts.append(f"strategy={args.strategy}")
    if args.pair:
        parts.append(f"pair={args.pair}")
    return " | ".join(parts)


# --------------------------------------------------------------------------- #
# Rich (pretty) rendering
# --------------------------------------------------------------------------- #
def render_rich(console, db_path, stats, args):
    currency = stats["total_currency"]
    currency_label = currency if currency and currency != "mixed" else ""
    total_abs = stats["total_profit_abs"]

    grid = Table.grid(padding=(0, 3))
    grid.add_column(justify="right", style="bright_black", no_wrap=True)
    grid.add_column()

    def metric(label, value, style=None):
        grid.add_row(label, Text(value, style=style) if style else value)

    metric(
        "Trades",
        f"{len(stats['trades'])} total | {len(stats['closed'])} closed | "
        f"{len(stats['open_trades'])} open",
    )
    metric(
        "Realized PnL",
        format_money(total_abs, currency_label or currency),
        f"bold {pnl_color(total_abs)}",
    )
    metric(
        "Return (weighted)",
        format_signed_percent(stats["weighted_pct"]),
        pnl_color(stats["weighted_pct"]),
    )
    if stats["n_scored"]:
        metric(
            "Win rate",
            f"{format_percent(stats['win_rate'])}  ({stats['wins']}/{stats['n_scored']})",
        )
    metric("Avg trade", format_signed_percent(stats["avg_pct"]), pnl_color(stats["avg_pct"]))
    if stats["date_min"]:
        metric(
            "Period",
            f"{format_dt(stats['date_min'], date_only=True)} "
            f"-> {format_dt(stats['date_max'], date_only=True)}",
        )

    flt = filter_label(args)
    border = pnl_color(total_abs) if total_abs is not None else "cyan"
    console.print(
        Panel(
            grid,
            title="[bold]PnL Summary[/bold]",
            subtitle=f"[bright_black]{db_path}"
            + (f"  |  {flt}" if flt else "")
            + "[/bright_black]",
            border_style=border,
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    if not stats["profit_trades"]:
        console.print("[yellow]No closed trades to summarize.[/yellow]")
    elif stats["best"] is not None and stats["best"] is not stats["worst"]:
        console.print(
            _trades_table(
                "Highlights",
                [("Best", *stats["best"]), ("Worst", *stats["worst"])],
            )
        )

    recent = recent_closed(stats, args.limit)
    if recent:
        console.print(
            _trades_table(
                f"Last {len(recent)} closed trades",
                [("", *t) for t in recent],
            )
        )

    if stats["open_trades"]:
        console.print(
            f"[bright_black]Note: {len(stats['open_trades'])} open trade(s) "
            "excluded from PnL.[/bright_black]"
        )


def _trades_table(title, entries):
    has_marker = any(marker for marker, *_ in entries)
    table = Table(
        title=title,
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAVY,
        pad_edge=False,
        expand=False,
    )
    if has_marker:
        table.add_column("", style="bold")
    table.add_column("ID", justify="right", style="bright_black")
    table.add_column("Pair", no_wrap=True)
    table.add_column("PnL", justify="right", no_wrap=True)
    table.add_column("%", justify="right", no_wrap=True)
    table.add_column("Closed", style="bright_black", no_wrap=True)
    table.add_column("Exit", style="italic")

    for marker, row, pnl_abs, pnl_pct in entries:
        color = pnl_color(pnl_abs)
        cells = []
        if has_marker:
            mark_color = "green" if marker == "Best" else "red" if marker == "Worst" else ""
            cells.append(Text(marker, style=mark_color))
        cells.extend(
            [
                str(row["id"]),
                row["pair"],
                Text(format_money(pnl_abs, row["stake_currency"]), style=color),
                Text(format_signed_percent(pnl_pct), style=color),
                format_dt(row["close_date"], minute=True),
                row["exit_reason"] or "-",
            ]
        )
        table.add_row(*cells)
    return table


# --------------------------------------------------------------------------- #
# Plain-text fallback (no rich / --plain)
# --------------------------------------------------------------------------- #
def _plain_trade_line(row, pnl_abs, pnl_pct):
    pnl_text = format_money(pnl_abs, row["stake_currency"])
    return (
        f"#{row['id']:<4} {row['pair']:<16} {pnl_text:>16} "
        f"{format_signed_percent(pnl_pct):>9}  {format_dt(row['close_date']):<19} "
        f"{row['exit_reason'] or '-'}"
    )


def render_plain(db_path, stats, args):
    currency = stats["total_currency"]
    suffix = ""
    if currency == "mixed":
        suffix = " (mixed stake currencies)"
    elif currency:
        suffix = f" {currency}"

    flt = filter_label(args)
    print("=" * 60)
    print("PnL Summary")
    print("=" * 60)
    print(f"  Database          : {db_path}")
    if flt:
        print(f"  Filters           : {flt}")
    print(
        f"  Trades            : {len(stats['trades'])} total | "
        f"{len(stats['closed'])} closed | {len(stats['open_trades'])} open"
    )
    print(
        f"  Realized PnL      : {format_money(stats['total_profit_abs'])}{suffix}"
    )
    print(f"  Return (weighted) : {format_signed_percent(stats['weighted_pct'])}")
    if stats["n_scored"]:
        print(
            f"  Win rate          : {format_percent(stats['win_rate'])} "
            f"({stats['wins']}/{stats['n_scored']})"
        )
    print(f"  Avg trade         : {format_signed_percent(stats['avg_pct'])}")
    if stats["date_min"]:
        print(
            f"  Period            : {format_dt(stats['date_min'], date_only=True)} "
            f"-> {format_dt(stats['date_max'], date_only=True)}"
        )
    print("=" * 60)

    if not stats["profit_trades"]:
        print("No closed trades to summarize.")
    elif stats["best"] is not None and stats["best"] is not stats["worst"]:
        print(f"  Best  : {_plain_trade_line(*stats['best'])}")
        print(f"  Worst : {_plain_trade_line(*stats['worst'])}")

    recent = recent_closed(stats, args.limit)
    if recent:
        print(f"\nLast {len(recent)} closed trades:")
        for entry in recent:
            print(f"  {_plain_trade_line(*entry)}")

    if stats["open_trades"]:
        print(
            f"\nNote: {len(stats['open_trades'])} open trade(s) excluded from PnL."
        )


def main():
    args = parse_args()
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    try:
        trades = fetch_trades(db_path, args.strategy, args.pair)
    except sqlite3.OperationalError as exc:
        print(f"SQLite error: {exc}")
        return 1

    if not trades:
        print("No trades found.")
        return 0

    stats = summarize(trades)

    if HAVE_RICH and not args.plain:
        render_rich(Console(), db_path, stats, args)
    else:
        render_plain(db_path, stats, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
