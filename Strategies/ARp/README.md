# ARp — Autoregressive freqtrade strategy

A [freqtrade](https://www.freqtrade.io) strategy (`ARp`) that fits a rolling autoregressive (AR)
model on lagged log-returns and goes long when the predicted next-period return exceeds a
quantile threshold. Native stops protect positions; a persistent hourly-close peak controls the trailing stop.
Runs on Binance USDT-margined futures (long-only), one position at a time.

> **Testing/running: Docker by default.** Use the pinned production image. A previous run found
> the global installation broken and version-mismatched; that is not a fresh environment check.
> The documented exception is native walk-forward/hyperopt in the `freqtrade` conda env — see
> [Walk-forward optimization](#walk-forward-optimization).

## Public source snapshot

Published for [ARp, Expérience #10](https://youtu.be/aocI1RWDC60). Strategy, WFO driver, loss and parameter export are copied from the ARp project on 2026-11-13. Runtime data, databases, logs and private credentials are excluded. Config trading settings are preserved; private values are placeholders. Set your own API credentials before starting services. No bot was started or backtest rerun for this publication.

Activate a Python environment with Freqtrade 2025.10 for the native research commands. On Windows, `run_wfo_sweep.ps1 -Python <path-to-python.exe>` selects that interpreter. `Modèle_AR.ipynb` is separate historical equity research, with outputs cleared; it additionally needs `eod`, `requests`, `pandas_market_calendars`, `matplotlib`, and `seaborn`, plus your own `API_EOD` environment variable.

## Repository layout

```
user_data/strategies/ARp.py             # the strategy
user_data/strategies/ARp.json           # canonical runtime parameters (see below)
user_data/strategies/binance_kline_provider.py  # custom Binance-futures kline downloader/store
user_data/strategies/wf_oos/ARpWFOOS.py # walk-forward OOS replay (params switch per period)
user_data/hyperopts/BestHyperOptLoss.py # custom hyperopt loss
user_data/config.json                   # freqtrade runtime config
docker-compose.yml / Dockerfile.technical  # bot + wfo-refit services (freqtradeorg/freqtrade:2025.10 + statsmodels, ...)
custom_hyperopt.py, async_hyperopts.py, randomize_defaults.py  # legacy source-mutating experiments
check_arp.py                            # production-method correctness checks, not a backtester
walk_forward.py                         # walk-forward research runs + live periodic refit
run_wfo_sweep.ps1                       # sweep over training/trading period sizes
apply_best_wfo.py                       # rank complete sweep runs, deploy the winning grid
parse_backtest_logs.py, show_pnl.py     # legacy text-log parser / closed-trade SQLite report
user_data/walk_forward/                 # run artifacts, hyperopt cache, deployed.json, live/ (not committed)
```

Market data, the trades DB, logs and backtest results live under `user_data/` and are
git-ignored (not committed).

## Parameters — single source of truth

**`user_data/strategies/ARp.json` (buy space) holds the parameter values. Edit them there.**

`ARp.py` does not repeat those numbers: the `IntParameter`/`DecimalParameter` calls take their
`default=` from `DEFAULTS`, which is read from `ARp.json` at import time. Only the search
**ranges** are defined in code. freqtrade also applies `ARp.json` over the defaults in
`ft_bot_start()`. Hyperopt overrides, edited declarations or invalid/incomplete files can still
produce different effective values; use the runtime log as the readback.

Once a walk-forward grid is deployed, the `wfo-refit` container rewrites `ARp.json` at every new
trading period (see [Rolling parameter updates](#rolling-parameter-updates)); do not hand-edit
it then. In dry-run/live, `bot_loop_start()` **hot-reloads** `ARp.json` when its modification time
changes: all six values must be present, numeric (integers for the two int parameters) and inside
the search ranges, otherwise the file is logged and ignored and the current values stay.

`FALLBACK_PARAMS` is a static safety net for an absent, unreadable, malformed or incomplete JSON
at import time; it is not kept in sync with the rolling updates. The legacy random-search helpers
instead remove the JSON and rewrite `default=` expressions in Python. They bypass this normal
workflow and must not be run against the active paper checkout.

`bot_loop_start()` synchronizes the native hard stop and logs the parameters after Freqtrade has applied its overrides in every runmode
(`ARp effective parameters (...)`) and warns if they differ from the last loaded file — check
that line to confirm what a backtest or the live bot really ran with.

Key knobs (buy space): `window_train_days`, `quantile_thres`, `nb_lags`, `stop_loss_pc`
(hard-stop loss fraction), `tp_pc` (trailing arm threshold), `trailing_faction`.

`calculate_ar_entries()` requires the three entry settings as keyword arguments
(`window_size_in_days`, `quantile`, `nb_lag`). Exit settings are read by the stop callbacks.

## Data

- The strategy's **deep history** (for the AR window) comes from a custom store at
  `user_data/data/custom/arp/<PAIR>-<tf>.feather`, fetched by `binance_kline_provider.py`.
  freqtrade's own dataframe is merged on top to supply the freshest candles in live mode.
- The **strategy's history loader** reads stored data only during backtest/hyperopt and does
  not download or overwrite it. Freqtrade itself can still query exchange metadata at startup.
  Populate the custom store first:

```bash
docker compose run --rm --entrypoint python freqtrade \
  /freqtrade/user_data/strategies/binance_kline_provider.py BTC/USDT 1h
```

- Freqtrade futures candles, mark prices and funding live under `user_data/data/binance/futures/`.
  For the August–September example below, prepare:

```bash
docker compose run --rm freqtrade download-data \
  --config /freqtrade/user_data/config.json \
  --timeframes 1m 5m 1h --timerange 20260601-20260927 --trading-mode futures
```

- `BinanceKlineProvider.validate_data` rejects gaps, duplicate/off-grid timestamps, non-finite
  values and impossible OHLCV. Downloads contain completed candles only. Refreshed duplicates
  replace older observations; failed or incomplete refreshes do not replace the stored file.
  Publication uses an atomic replacement, and freshness follows candle timestamps, not file age.

## Common commands (Docker)

Inside the container the config path is `/freqtrade/user_data/config.json` (`user_data` is
volume-mounted). A one-off container does not restart the trading container, but shares writable
files with it. Hyperopt directly on production `ARp` can overwrite `ARp.json`; use isolated copies.
Multi-line examples use shell `\` continuations; in PowerShell use one line or backticks.

```bash
# Live/dry-run bot (default compose command; dry_run is enabled in config.json)
docker compose up -d freqtrade

# Backtest
docker compose run --rm freqtrade backtesting \
  --strategy ARp --config /freqtrade/user_data/config.json \
  --timeframe 1h --timeframe-detail 1m --timerange 20260801-20260927 --cache none

# Hyperopt: ONLY in an isolated checkout, because this can overwrite ARp.json.
# --analyze-per-epoch is REQUIRED: ARp computes its entries in populate_indicators, and without
# the flag freqtrade reuses one indicator pass, so the buy params are silently NOT optimized.
docker compose run --rm freqtrade hyperopt \
  --strategy ARp --config /freqtrade/user_data/config.json \
  --hyperopt-loss BestHyperOptLoss --spaces buy --analyze-per-epoch \
  --timeframe 1h --timerange 20260801-20260927 --min-trades 50 -e 5000

# Inspect best hyperopt result
docker compose run --rm freqtrade hyperopt-show --best -n -1
```

Reporting (host Python is fine for these read-only scripts):

```bash
python show_pnl.py --db user_data/tradesv3.sqlite --limit 10
python parse_backtest_logs.py
```

`show_pnl.py` excludes open-position P&L. Its weighted return divides closed P&L by cumulative
closed stakes, not the initial wallet. `parse_backtest_logs.py` scans the hard-coded
`backtest_logs_15m/` folder and old text tables; it accepts no path argument and does not read
current native ZIP/JSON exports. Use Freqtrade's exports for current backtest analysis.

## Walk-forward optimization

`walk_forward.py` tests the *process*, not a parameter set. For every period it hyperopts the
buy space on the trailing training window (T months) and selects parameters deterministically:
hygiene filter (min trades scaled to the window, PF >= 1.2 with zero-loss epochs counted as
infinite PF, DD <= 0.35, positive profit), greedy clustering of the 45 best epochs, then the
biggest cluster's **medoid** — an epoch the hyperopt actually evaluated. A period where nothing
passes carries the previous choice (flat before the first fit).

The out-of-sample test is **one continuous native backtest** (`ARpWFOOS`, 1h candles, no detail
timeframe) over all trading periods (S months each), with the parameters switched at each
boundary. Open positions carry across boundaries, as in the dry-run bot when `ARp.json` is
replaced; only a position still open at the very end is force-closed. The report marks the
account to market hourly (closes only; an open trade's funding is booked at its exit) and checks
that the curve ends at Freqtrade's `profit_total`. Criteria: profit > 0, trade-level PF >= 1.15,
>= 50% of periods with positive marked-to-market return, max marked-to-market drawdown <= 0.35
-> ADOPT or REJECT. Those labels implement the script's rules; they are not proof of an edge.

Safeguards:
- **Coverage gate**: before any Freqtrade call the driver refuses ranges not covered by the
  custom store, the 1h futures candles (incl. 750 startup candles), funding and mark data
  (Freqtrade itself only warns, e.g. when funding ends early).
- **Hyperopt cache** `user_data/walk_forward/_hyperopt_cache/<fingerprint>/`: one `.fthypt` per
  training window, epochs, seed and min-trades. The seed derives from the window, so grids with
  other trading-period sizes reuse the same windows. The fingerprint hashes `ARp.py`, the kline
  provider, `ARpWFOOS.py`, the loss and the trading-relevant config keys, so code or config
  changes never reuse stale epochs. Each window hyperopts a renamed strategy copy there, so
  Freqtrade's auto-export can never touch production files.
- **Run manifest**: a run directory refuses to continue under other arguments or another
  fingerprint (use a new `--run-id`). Stored history up to `--end` is assumed immutable.
- `--phase report` only rebuilds the report files from existing artifacts.

Run directory `user_data/walk_forward/<run-id>/`: `manifest.json`, `driver.log`, `oos/` (strategy
copies, `wf_schedule.json`, backtest zip), `segments.csv`, `equity.csv`, `report.md`, `report.json`.

> **The one exception to Docker-only:** research runs execute **natively** in the `freqtrade`
> conda env (1 core via `run_wfo_sweep.ps1`); on Windows the driver sets `PYTHONNOUSERSITE=1`
> for its Freqtrade subprocesses so the broken global site-packages cannot leak in. Keep the
> conda env's Freqtrade version equal to the pinned image (`2025.10`).

```bash
# one grid (native interpreter)
python walk_forward.py \
  --run-id wf2_T12_S1 --train-months 12 --step-months 1

# smoke run: first two periods, few epochs
python walk_forward.py \
  --run-id wf2_smoke_T12_S1 --train-months 12 --step-months 1 --max-segments 2 --epochs 30

# rebuild the report from existing artifacts
python walk_forward.py --run-id wf2_T12_S1 --phase report
```

Runs made before the rolling-update rewrite (`wf1`, `wf_4_1`, `wf_6_1`, `wf_8_1`, `smoke`) have
no manifest; they are historical evidence only and are skipped by `apply_best_wfo.py`.

### Sweep over period sizes

`run_wfo_sweep.ps1` runs T ∈ {1, 2, 4, 6, 8, 12} × S ∈ {1, 2, 3} months (IDs `wf2_T{T}_S{S}`,
S=1 first so the others reuse its cached windows) at 300 epochs on one core. Change `$TAG` after
any code/config change. Then:

```bash
python apply_best_wfo.py --dry-run   # rank complete runs of the current fingerprint
python apply_best_wfo.py             # write user_data/walk_forward/deployed.json
```

`apply_best_wfo.py` ranks complete runs by marked-to-market return over the OOS window they all
share (longer training starts trading later) and deploys the best grid **even when its verdict is
REJECT** — choosing T and S on this sweep is an accepted macro-level fit. It writes only
`deployed.json`; it never touches the trades database or restarts containers.

**Grid used in the video: 8 months training / 1 month trading (`wf2_T8_S1`)**, deployed 2026-10-02 and kept
on 2026-10-09. The sweep (`wf2`, data to 2026-09-27, all 18 grids REJECT) ranked 4/1 first by
common-window return (+140% vs +76% for 8/1, 2023-01 to 2026-09), but 8/1 has the best profit
factor (1.11) and lowest drawdown (48.7%) and 4/1's lead rests on one stretch, so 8/1 was chosen.
Running `apply_best_wfo.py` without `--dry-run` replaces it with the ranking winner; it prints
the grid it replaces.

### Rolling parameter updates

The compose service `wfo-refit` (container `ARp_wfo`, 0.5 CPU by a central `cpu_limits`
override, 1G, one BLAS thread) checks hourly. When a new period of the deployed grid has started (boundaries
`start + T + k·S` months, as in the research run) it downloads 1h futures, funding and mark
candles, hyperopts the latest T-month window (cached as above), selects parameters with the same
rules (nothing passes -> the grid's previous choice), atomically replaces
`user_data/strategies/ARp.json` and writes `user_data/walk_forward/live/T{T}_S{S}/<period>.json`.
The `ARp` bot hot-reloads the file on its next loop; the trades database and open position stay,
and the stop ratchet never lowers an open trade's stop. The new parameters take effect when the
refit finishes (about 4 h after the boundary: ~50 s per epoch at 0.5 CPU), whereas the research backtest switches exactly
at the boundary. Log: `user_data/logs/wfo_live.log`, subprocess output in
`user_data/walk_forward/live/refit.log`. Without `deployed.json` the container idles. To deliberately use the video grid, create `user_data/walk_forward/` and copy `deployed.example.json` to `user_data/walk_forward/deployed.json`. This is a grid specification, not a trained result or a profitability recommendation; a fresh refit requires the historical data above.

```bash
docker compose up -d wfo-refit
# refit once without writing ARp.json
docker compose run --rm --no-deps wfo-refit "python walk_forward.py --phase live --dry-run"
```

## Notes

- `dry_run: true` and `trading_mode: futures` (isolated, 1x, long-only) by default.
- Exits: the native hard stop follows `stop_loss_pc` (set per period by the walk-forward refit, see `ARp.json`). The trail arms when the
  highest completed hourly close exceeds `+tp_pc` relative to entry, then sets a net-profit target
  of `peak / entry - 1 - tp_pc * trailing_faction`. Entry/exit fees and accrued funding are included
  when converting that target to a stop price. The price never decreases, even after restart.
  `custom_stoploss()` updates from completed hours; `custom_exit()` only catches a newly computed
  stop already crossed by the current price. Exit orders are market orders; entries remain limit.
  Accounting supports the configured long, 1x USDT future. The stop is local in dry-run and cannot
  guarantee a fill at its threshold during price gaps or a feed outage.
- Container `ARp`, one pair (`BTC/USDT:USDT`), `max_open_trades: 1`, API on `127.0.0.1:3001`.
  Compose limits are 0.1 CPU and 512M (`ARp_wfo`: 0.5 CPU, 1G). CPU and exchange rate limits are
  managed by the parent workspace's `cpu_limits.bat` / `rate_limits.bat` policies, not manual
  per-project overrides.
- The configured strategy and stop-state clock are hourly. Legacy 15m random-search scripts
  are not a validated alternative to the current configuration.
- `commands.txt` points here. `best_1h.txt`, `best_4h.txt`, `user_data/strategies/old/`, saved
  walk-forward reports/copies and the notebook are historical artifacts, not current settings
  or performance recommendations. Their recorded results remain unchanged.
  Frozen strategy copies also retain superseded claims about exit equivalence, refresh timing
  and trailing distance; those comments are historical text, not validation of the current bot.

## Backtest / dry-run consistency

Current parity checks use **Freqtrade's `backtesting` command**, with the pinned image,
strategy and parameters, matching futures candles and fees, and historical funding. Download the detail
timeframe before using `--timeframe-detail 1m`; compare with `5m` to measure sensitivity to
intracandle execution assumptions. Backtest candle fills and dry-run order-book fills can differ.

- Entries remain stateless. Refits follow a fixed 25-hour schedule anchored at the UTC epoch,
  and always require the configured full training window plus lags. Prefix/history-length and
  future-price perturbations must not change signals for the same available observations.
- Only completed hourly candles update the trailing peak. The entry-hour close is eligible
  after that hour ends. `arp_stop_v2` custom data on each Freqtrade Trade stores the peak,
  last processed candle and protective price, preserving them beyond the dataframe window.
- Existing positions without this state reconstruct it from stored history plus the fresh
  dataframe. Missing history preserves existing protection and retries; deployment preflight
  requires complete reconstruction. Current prices and intrabar highs never define the peak.
- `bot_loop_start()` applies the loaded `stop_loss_pc` before opening trades, including hyperopt.
  Exported parameter JSON derives native `stoploss` from that same value.

The September 27 correction preserves the existing paper database and open BTC trade.
`user_data/data/arp_cutover_20260927/` contains the repair/validation evidence, database backup,
and cutover state. Compare corrected behavior **from cutover forward**; do not reinterpret earlier
trades. Freqtrade backtests start flat, so compare full trade/equity results from a common flat
boundary after the inherited trade closes. Until then, compare the carried trade's stop decisions
against its saved state; a flat-start backtest is not the inherited account's equity curve.

Runnable checks of production methods (not a second backtester):

```bash
docker compose run --rm --no-deps -v "${PWD}:/workspace:ro" --entrypoint python freqtrade \
  /workspace/check_arp.py --history /freqtrade/user_data/data/custom/arp/BTC_USDT-1h.feather
```


## Publication validation

The publication copy is checked statically (Python syntax, JSON/notebook structure, PowerShell syntax, local references, and secret/runtime-file exclusions). `check_arp.py` remains the runnable production-method check for a prepared Freqtrade environment. This publication does not establish new performance results.
