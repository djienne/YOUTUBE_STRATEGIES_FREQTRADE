import numpy as np
import pandas as pd
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Dict, Tuple
import logging
from statsmodels.api import add_constant
from freqtrade.strategy import DecimalParameter, IStrategy, IntParameter, stoploss_from_absolute
from binance_kline_provider import BinanceKlineProvider
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SINGLE SOURCE OF TRUTH for the tunable parameter VALUES.
#
# user_data/strategies/ARp.json (buy space) is that source: freqtrade loads it
# in ft_bot_start() and it overrides whatever `default=` says, in backtest,
# hyperopt and live alike. Read the defaults from the same file, then log the
# effective values after overrides; hyperopt or source edits can still change them.
# In dry-run/live the rolling walk-forward refit replaces ARp.json each trading
# period and bot_loop_start() hot-reloads it.
#
# FALLBACK_PARAMS is a static safety net for absent/malformed files and missing
# keys at import; it does not follow the rolling updates. Legacy random search
# removes ARp.json and rewrites Parameter default= expressions instead.
#
# The numeric RANGES in the IntParameter/DecimalParameter calls below are the
# hyperopt search space and are deliberately code-side, not in the JSON.
# ---------------------------------------------------------------------------
FALLBACK_PARAMS: Dict[str, float] = {
    "window_train_days": 549,
    "quantile_thres": 0.786,
    "nb_lags": 5,
    "stop_loss_pc": 0.10,
    "tp_pc": 0.18,
    "trailing_faction": 0.79,
}

PARAM_FILE = Path(__file__).with_suffix(".json")


def _param_defaults() -> Dict[str, float]:
    """Read the buy-space values from ARp.json, falling back to FALLBACK_PARAMS."""
    try:
        if PARAM_FILE.is_file():
            # utf-8-sig: tolerate a BOM, which Windows editors and PowerShell add readily.
            # Without it a BOM makes this silently fall back to FALLBACK_PARAMS.
            buy = json.loads(PARAM_FILE.read_text(encoding="utf-8-sig")).get("params", {}).get("buy", {})
            if buy:
                return {k: buy.get(k, v) for k, v in FALLBACK_PARAMS.items()}
    except Exception as e:  # malformed/unreadable file must not break strategy import
        logger.warning("Could not read %s (%s); using FALLBACK_PARAMS.", PARAM_FILE, e)
    return dict(FALLBACK_PARAMS)


DEFAULTS = _param_defaults()


class ARp(IStrategy):
    """
    Autoregressive strategy for cryptocurrency trading.
    
    This strategy uses an autoregressive model to predict future returns based on lagged returns.
    It generates trading signals when the predicted return exceeds a threshold.
    """
    
    # Strategy parameters
    minimal_roi = {"0": 5000}
    stoploss = -DEFAULTS['stop_loss_pc']
    timeframe = '1h'
    # NOTE: the AR window lookback is satisfied from the custom deep-history store loaded in
    # calculate_ar_entries (NOT from freqtrade's passed dataframe), so startup_candle_count does
    # not need to cover window_train_days. It only controls how many leading candles freqtrade
    # trims from the backtest range; keep it modest. Changing it shifts the backtest start.
    startup_candle_count: int = 750
    can_short: bool = False
    use_custom_stoploss: bool = True
    use_exit_signal: bool = True         # gap-through guard only; native stops handle exits
    process_only_new_candles: bool = True
    order_types = {'entry': 'limit', 'exit': 'market', 'stoploss': 'market',
                   'stoploss_on_exchange': False}
    STOP_STATE_KEY = 'arp_stop_v2'

    def version(self) -> str:
        return '2026-09-27-close-stop-v2'

    def __init__(self, config):
        super().__init__(config)
        self._data_cache = {}
        self._last_data_fetch_time = {}
        self._active_downloads = {}
        self._last_download_attempt = {}
        self._logged_parameters = None
        self._param_mtime = None
        self._file_params = dict(DEFAULTS)

    # Hyperparameters. Values come from DEFAULTS (i.e. ARp.json) - see the module header.
    # Only the RANGES are defined here; never hard-code a value in this block.
    window_train_days = IntParameter(7, 730, default=DEFAULTS['window_train_days'], space='buy', optimize=True)
    quantile_thres = DecimalParameter(0.750, 0.999, default=DEFAULTS['quantile_thres'], decimals=3, space='buy', optimize=True)
    nb_lags = IntParameter(3, 16, default=DEFAULTS['nb_lags'], space='buy', optimize=True)
    # stop_loss_pc defines the net-loss floor; market fills can overshoot its price.
    # Upper bound kept tight so hyperopt cannot reintroduce an effectively-disabled stop
    # (a wide value like 0.73 means "exit only at -73%", which traps losing positions forever).
    stop_loss_pc = DecimalParameter(0.05, 0.20, default=DEFAULTS['stop_loss_pc'], decimals=2, space='buy', optimize=True)
    tp_pc = DecimalParameter(0.01, 0.20, default=DEFAULTS['tp_pc'], decimals=2, space='buy', optimize=True)
    trailing_faction = DecimalParameter(0.01, 0.80, default=DEFAULTS['trailing_faction'], decimals=2, space='buy', optimize=True)

    def _reload_param_file(self) -> None:
        """Dry/live: apply ARp.json whenever the WFO refit container replaces it.

        The writer swaps the file atomically (os.replace), so a changed mtime means a complete
        file. Invalid or out-of-range values are rejected and the current values kept.
        """
        try:
            mtime = PARAM_FILE.stat().st_mtime_ns
        except OSError:
            return
        if mtime == self._param_mtime:
            return
        self._param_mtime = mtime
        try:
            buy = json.loads(PARAM_FILE.read_text(encoding="utf-8-sig"))["params"]["buy"]
            new = {}
            for name in FALLBACK_PARAMS:
                param, value = getattr(self, name), buy[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{name}={value!r} is not a number")
                if isinstance(param, IntParameter):
                    if value != int(value):
                        raise ValueError(f"{name}={value!r} is not an integer")
                    value = int(value)
                if not param.low <= value <= param.high:
                    raise ValueError(f"{name}={value!r} outside {param.low}..{param.high}")
                new[name] = value
        except Exception as e:
            logger.error("Ignoring %s (%s); keeping current parameters.", PARAM_FILE.name, e)
            return
        for name, value in new.items():
            getattr(self, name).value = value
        self._file_params = {name: getattr(self, name).value for name in new}

    def bot_loop_start(self, current_time, **kwargs) -> None:
        """Runs after parameter loading, before entries, including every hyperopt epoch."""
        if self.config.get('runmode') in ('live', 'dry_run'):
            self._reload_param_file()
        effective = {name: getattr(self, name).value for name in FALLBACK_PARAMS}
        self.stoploss = -float(self.stop_loss_pc.value)
        if effective == self._logged_parameters:
            return
        self._logged_parameters = effective
        logger.info(
            "ARp effective parameters (%s): %s",
            self.config.get('runmode', 'unknown'), effective,
        )
        drift = {k: (self._file_params[k], v) for k, v in effective.items()
                 if self._file_params[k] != v}
        if drift:
            logger.warning(
                "ARp parameter drift - %s differ from %s (shown as file -> effective). "
                "Expected during hyperopt; otherwise the parameter sources are out of sync.",
                sorted(drift), PARAM_FILE.name,
            )
    
    # Minimum gap between background-download attempts for the same (pair, timeframe)
    _DOWNLOAD_RETRY_BACKOFF = timedelta(minutes=30)

    def _timeframe_to_ms(self, timeframe: str) -> int:
        """
        Convert a timeframe string to milliseconds.
        
        Args:
            timeframe (str): Timeframe string (e.g., '1h', '15m', etc.)
            
        Returns:
            int: Timeframe in milliseconds
            
        Raises:
            ValueError: If the timeframe unit is not supported
        """
        unit = timeframe[-1]
        num = int(timeframe[:-1])
        
        if unit == 'm':  # minutes
            return num * 60 * 1000
        elif unit == 'h':  # hours
            return num * 60 * 60 * 1000
        elif unit == 'd':  # days
            return num * 24 * 60 * 60 * 1000
        elif unit == 'w':  # weeks
            return num * 7 * 24 * 60 * 60 * 1000
        else:
            raise ValueError(f"Unsupported timeframe unit: {unit}")

    def load_ohlcv_data_df(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """
        Load OHLCV data from custom storage or Binance Futures API.
        Reuse history while its last candle close is less than 24 hours old.
        Stale history is served while a background refresh runs; failed attempts
        are retried subject to a 30-minute backoff. The entry path validates the
        history after merging Freqtrade's recent candles. Backtest/hyperopt only
        read the stored file and never start a download here.

        Parameters:
            symbol (str): Trading pair (e.g., 'BTC/USDT').
            timeframe (str): Timeframe (e.g., '1h', '15m', etc.).

        Returns:
            pd.DataFrame: DataFrame of OHLCV data.
        
        Raises:
            RuntimeError: If data is not ready (downloading or missing).
        """
        # Clean symbol for provider (remove :USDT suffix if present)
        provider_symbol = symbol.split(':')[0]

        provider = BinanceKlineProvider(user_data_dir=self.config.get("user_data_dir"))
        filename = provider.get_custom_data_path(provider_symbol, timeframe)
        cache_key = (provider_symbol, timeframe)
        now = datetime.now(timezone.utc)
        runmode = self.config.get('runmode', 'unknown')

        # --- Backtest / hyperopt: stored data only -------------------------------------------
        # Never hit the network or overwrite files in these modes: backtests must be
        # deterministic and reproducible offline. Download history ahead of time with the
        # binance_kline_provider CLI, e.g.
        #   python user_data/strategies/binance_kline_provider.py BTC/USDT 1h
        if runmode in ('backtest', 'hyperopt'):
            cached_df = self._data_cache.get(cache_key)
            if cached_df is not None:
                return cached_df.copy(deep=True)
            if os.path.exists(filename):
                try:
                    df = pd.read_feather(filename)
                    provider.validate_data(df, timeframe)
                except Exception as e:
                    logger.error(f"Failed to read stored data {filename}: {e}")
                    raise
                self._data_cache[cache_key] = df.copy(deep=True)
                return df
            raise RuntimeError(
                f"No stored history for {provider_symbol} ({timeframe}) at {filename}. "
                f"Backtest/hyperopt does not download data; fetch it first, e.g.: "
                f"python user_data/strategies/binance_kline_provider.py {provider_symbol} {timeframe}"
            )

        # --- Live / dry-run: keep data fresh, but never block while usable data exists -------

        # 1. Fresh in-memory cache (refreshed at most once per 24h)
        cached_df = self._data_cache.get(cache_key)
        last_fetch = self._last_data_fetch_time.get(cache_key)
        if cached_df is not None and last_fetch is not None and (now - last_fetch) < timedelta(hours=24):
            return cached_df.copy(deep=True)

        # 2. Read whatever is on disk (it may be stale)
        disk_df = None
        if os.path.exists(filename):
            try:
                disk_df = pd.read_feather(filename)
                provider.validate_data(disk_df, timeframe)
            except Exception as e:
                logger.error(f"Failed to read {filename}: {e}. Will re-download.")
                disk_df = None
            last_close = (pd.to_datetime(disk_df['date'].iloc[-1], utc=True)
                          + pd.Timedelta(milliseconds=self._timeframe_to_ms(timeframe))) if disk_df is not None else None
            if last_close is not None and timedelta(0) <= now - last_close < timedelta(hours=24):
                self._data_cache[cache_key] = disk_df.copy(deep=True)
                self._last_data_fetch_time[cache_key] = last_close
                return disk_df
            if disk_df is not None:
                logger.info(
                    f"Data file {filename} is stale (last candle closes at {last_close}); "
                    f"serving it now and refreshing in the background."
                )
        else:
            logger.info(f"No data file found at {filename}. Triggering background download...")

        # 3. Kick off a throttled background refresh (does not block this call)
        start_date = datetime(2019, 1, 1, tzinfo=timezone.utc)
        if disk_df is not None:
            start_date = pd.to_datetime(disk_df['date'].iloc[0], utc=True).to_pydatetime()
        self._trigger_background_download(provider, provider_symbol, timeframe, start_date, cache_key, now)

        # Serve usable stored history during refresh. Recent Freqtrade candles are
        # merged and validated before entries; existing native stops remain active.
        if disk_df is not None:
            return disk_df

        # 5. Nothing usable yet (first run): data genuinely not ready.
        raise RuntimeError(f"Triggered background download for {provider_symbol}. Data not ready.")

    def _trigger_background_download(self, provider, provider_symbol: str, timeframe: str,
                                     start_date: datetime, cache_key: Tuple[str, str],
                                     now: datetime) -> None:
        """
        Start a daemon thread that refreshes the stored history, unless one is already running
        or the previous attempt was too recent (throttled by _DOWNLOAD_RETRY_BACKOFF). On
        success the in-memory cache is refreshed so the next candle serves fresh data.
        """
        # Skip if a download is already in flight; drop the handle once it has finished.
        existing = self._active_downloads.get(cache_key)
        if existing is not None:
            if existing.is_alive():
                return
            del self._active_downloads[cache_key]

        # Throttle retries so a persistent failure does not spawn a thread every candle.
        last_attempt = self._last_download_attempt.get(cache_key)
        if last_attempt is not None and (now - last_attempt) < self._DOWNLOAD_RETRY_BACKOFF:
            return

        def download_task():
            logger.info(f"Starting background download for {provider_symbol}...")
            try:
                df = provider.download_and_save(provider_symbol, timeframe, start_date)
                if df is not None and not df.empty:
                    # Refresh cache so the next candle serves fresh data without a disk round-trip.
                    self._data_cache[cache_key] = df.copy(deep=True)
                    self._last_data_fetch_time[cache_key] = (
                        pd.to_datetime(df['date'].iloc[-1], utc=True)
                        + pd.Timedelta(milliseconds=self._timeframe_to_ms(timeframe))
                    )
                logger.info(f"Background download for {provider_symbol} completed successfully.")
            except Exception as e:
                logger.error(f"Background download for {provider_symbol} failed: {e}")

        thread = threading.Thread(target=download_task, daemon=True)
        self._active_downloads[cache_key] = thread
        self._last_download_attempt[cache_key] = now
        thread.start()

    def convert_days_to_timeframe(self, days: int, timeframe: str) -> int:
        """
        Convert a number of days into an approximate number of candles based on the timeframe.
        
        Args:
            days (int): Number of days
            timeframe (str): Timeframe string
            
        Returns:
            int: Number of candles
            
        Raises:
            ValueError: If the timeframe is invalid
        """
        conversions = {
            "1d": days,
            "1h": days * 24,
            "12h": days * 2,         # 2 candles per day
            "4h": days * 6,          # 6 candles per day
            "15m": (days * 24 * 60) // 15,
            "5m": (days * 24 * 60) // 5,
            "1m": days * 24 * 60,
            "1w": days // 7,         # one candle per week
        }
        
        result = conversions.get(timeframe)
        if result is None:
            raise ValueError(f"Invalid timeframe: {timeframe}")
            
        return result

    def _prepare_data_for_signal(self, df: pd.DataFrame, nb_lag: int) -> pd.DataFrame:
        """
        Prepare data for signal calculation by computing log returns and lagged features.

        Args:
            df (pd.DataFrame): DataFrame with OHLCV data
            nb_lag (int): Number of lags to create (includes current period as lag0)

        Returns:
            pd.DataFrame: DataFrame with log returns and lagged features
        """
        # Make a copy to avoid modifying the original
        df = df.copy()

        # Calculate log returns
        df['log_returns'] = np.log(df['close']/df['close'].shift(1))

        # Create lagged features including current period (lag0) to predict next period
        # At row i: lag0=log_returns[i], lag1=log_returns[i-1], ..., used to predict log_returns[i+1]
        for lag in range(nb_lag):
            df[f'log_returns_lag{lag}'] = df['log_returns'].shift(lag)

        return df

    def _calculate_regression_parameters(
        self, window_data: pd.DataFrame, lag_columns: List[str], quantile: float
    ) -> Tuple[np.ndarray, float]:
        """
        Calculate regression parameters and threshold for signal generation.

        Trains an AR model to predict the NEXT period's return (one-step-ahead prediction).
        At row i, uses [log_returns[i], log_returns[i-1], ...] to predict log_returns[i+1].

        Args:
            window_data (pd.DataFrame): Data window for regression
            lag_columns (List[str]): List of lag column names (lag0, lag1, ...)
            quantile (float): Threshold quantile

        Returns:
            Tuple[np.ndarray, float]: Regression coefficients and threshold
        """
        # Prepare regression inputs - predict NEXT period's return
        y = window_data['log_returns'].shift(-1)  # Shift target forward by 1
        X = add_constant(window_data[lag_columns], has_constant='add')

        # Drop rows the fit cannot use: the last row (NaN target after the shift) and any row
        # with an incomplete lag vector. The leading rows of the very first training window
        # have NaN lags; without this mask lstsq would return all-NaN coefficients and the
        # strategy would silently stop signalling.
        valid_mask = ~y.isna() & ~X.isna().any(axis=1)
        y = y[valid_mask]
        X = X[valid_mask]
        if len(X) < len(lag_columns) + 2 or not np.isfinite(X.to_numpy()).all() or not np.isfinite(y).all():
            raise ValueError('Insufficient finite observations for AR fit')

        # Fit the regression model using least squares
        phis = np.linalg.lstsq(X, y, rcond=None)[0]

        # Compute predictions for the entire rolling window
        window_preds = X @ phis

        # Determine the threshold based on the desired quantile
        threshold = np.quantile(window_preds, quantile)

        return phis, threshold

    def combine_dataframes_without_duplicates(self, df1, df2):
        """
        Merge on UTC candle-open timestamps, keeping df2's row on overlaps.
        Columns are unioned; indicator columns absent from one input may contain NaN.
        The sorted result has a fresh integer index. Input date columns are normalized
        in place, so callers needing untouched inputs should pass copies.
        
        Args:
            df1 (pd.DataFrame): First dataframe
            df2 (pd.DataFrame): Second dataframe
        
        Returns:
            pd.DataFrame: Combined dataframe without duplicates
        """
        # Ensure date columns are datetime and UTC-aware
        for df in [df1, df2]:
            if not pd.api.types.is_datetime64_any_dtype(df['date']):
                df['date'] = pd.to_datetime(df['date'])
            
            if df['date'].dt.tz is None:
                df['date'] = df['date'].dt.tz_localize('UTC')
            else:
                df['date'] = df['date'].dt.tz_convert('UTC')

        # Set 'date' column as index for both dataframes
        df1 = df1.set_index('date')
        df2 = df2.set_index('date')
        
        # Concatenate the dataframes
        combined_df = pd.concat([df1, df2], axis=0)
        # Drop duplicate index entries, keep the most recent occurrence
        combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
        # Reset index but keep 'date' as a column and sort
        combined_df = combined_df.reset_index().sort_values('date').reset_index(drop=True)

        return combined_df

    # Fixed UTC-epoch schedule: backfills and dataframe lengths cannot move refits.
    REFIT_EVERY = 25
    # How many trailing candles get an entry signal computed in live/dry-run. Signals are
    # stateless, so this only bounds the work done per candle - it cannot change any value.
    LIVE_LOOKBACK = 300

    def _model_anchor(self, date) -> pd.Timestamp:
        step = self._timeframe_to_ms(self.timeframe) * 1_000_000 * self.REFIT_EVERY
        return pd.Timestamp((pd.Timestamp(date).value // step) * step, tz='UTC')

    def calculate_ar_entries(self, pair: str, dataframe: pd.DataFrame, *,
                             window_size_in_days: int,
                             quantile: float,
                             nb_lag: int) -> pd.DataFrame:
        """
        Add a stateless `ar_entry` column: 1 where the AR model predicts a next-period return
        above the quantile threshold, else 0.

        Deliberately stateless - it tracks no position, entry price or trailing state.
        freqtrade owns all of that, in backtest and live alike, and native stops handle exits.
        Evaluated candles with the same full usable history have the same signal in
        either mode. Dry/live mode computes only the final LIVE_LOOKBACK candles;
        older returned rows are left at zero and are not parity-comparison samples.

        All parameters are keyword-only and REQUIRED on purpose: they must always come from the
        strategy's Parameter objects (i.e. ARp.json) via populate_indicators, so this function
        can never introduce a competing set of default values.
        """
        if 'date' not in dataframe.columns:
            raise ValueError("DataFrame must contain a 'date' column.")

        runmode = self.config.get('runmode', 'unknown')
        is_backtest = runmode in ('backtest', 'hyperopt')

        df_out = dataframe.copy()
        df_out['ar_entry'] = 0

        try:
            # Deep history for the AR window comes from the custom feather store.
            df = self.load_ohlcv_data_df(pair, self.timeframe)
        except Exception as e:
            # No history -> no new entries. Existing native stops remain in force.
            logger.error("Error loading data for %s: %s. Blocking new entries.", pair, e)
            return df_out

        # freqtrade's own dataframe is grafted on top to supply the freshest candles (the store
        # is refreshed at most once per 24h). Both feeds are Binance USDT-M futures klines.
        try:
            df = self.combine_dataframes_without_duplicates(df, dataframe.copy())
            cutoff = pd.to_datetime(dataframe['date'], utc=True).max()
            df = df.loc[df['date'] <= cutoff].reset_index(drop=True)
            BinanceKlineProvider.validate_data(df, self.timeframe)
            window_size = self.convert_days_to_timeframe(window_size_in_days, self.timeframe)
            df = self._prepare_data_for_signal(df, nb_lag)
        except ValueError as e:
            logger.error("Invalid history for %s: %s. Blocking new entries.", pair, e)
            return df_out

        lag_columns = [f'log_returns_lag{lag}' for lag in range(nb_lag)]
        n_rows = len(df)

        # Only rows that exist in the caller's dataframe can end up in the output, so computing
        # anything before its first candle is pure waste (the deep-history store can be many
        # times longer than the backtest range). Signals are stateless and their model is
        # time-anchored, so narrowing the loop cannot change a single computed value.
        first_needed = int(df['date'].searchsorted(pd.to_datetime(dataframe['date'], utc=True).min(), side='left'))
        start_idx = first_needed
        if not is_backtest:
            start_idx = max(start_idx, n_rows - self.LIVE_LOOKBACK)
        if start_idx >= n_rows:
            logger.error("Not enough candles for %s to compute any signal.", pair)
            return df_out

        lag_matrix = df[lag_columns].to_numpy()
        dates = df['date']
        entries = np.zeros(n_rows, dtype=np.int64)

        phis = None
        threshold = None
        fitted_at = None

        for i in range(start_idx, n_rows):
            anchor_date = self._model_anchor(dates.iloc[i])
            anchor = int(dates.searchsorted(anchor_date))
            # Full configured window plus complete lag vectors; never shorten the model.
            if anchor - window_size < nb_lag:
                if i == n_rows - 1:
                    logger.error('Insufficient history for %s: need %s days plus lags/refit margin. Blocking entry.', pair, window_size_in_days)
                continue
            if anchor != fitted_at:
                try:
                    phis, threshold = self._calculate_regression_parameters(
                        df.iloc[anchor - window_size:anchor], lag_columns, quantile
                    )
                except (ValueError, np.linalg.LinAlgError) as e:
                    logger.error('AR fit failed for %s: %s. Blocking entries.', pair, e)
                    return df_out
                fitted_at = anchor
                if not is_backtest:
                    logger.info(
                        "AR model refit for %s at %s: threshold=%.6f, coeffs=%s",
                        pair, dates.iloc[anchor], threshold, phis[:3],
                    )

            # Features at row i are [log_returns[i], log_returns[i-1], ...]; the prediction is
            # for log_returns[i+1], and freqtrade fills the entry on candle i+1. No lookahead.
            pred = float(np.dot(np.insert(lag_matrix[i], 0, 1), phis))
            entries[i] = 1 if pred > threshold else 0

            if not is_backtest and i == n_rows - 1:
                logger.info(
                    "AR prediction for %s at %s: pred=%.6f, threshold=%.6f, entry=%s",
                    pair, dates.iloc[i], pred, threshold, bool(entries[i]),
                )

        df['ar_entry'] = entries
        df = df.drop_duplicates(subset=['date'], keep='last').sort_values('date')
        entry_map = df.set_index('date')['ar_entry']

        # Align the map's timezone with the input dataframe before joining.
        if df_out['date'].dt.tz is None:
            if entry_map.index.tz is not None:
                entry_map.index = entry_map.index.tz_convert('UTC').tz_localize(None)
        else:
            if entry_map.index.tz is None:
                entry_map.index = entry_map.index.tz_localize('UTC')
            else:
                entry_map.index = entry_map.index.tz_convert(df_out['date'].dt.tz)

        df_out['ar_entry'] = df_out['date'].map(entry_map).fillna(0).astype(int)
        return df_out

    @staticmethod
    def _stop_price_for_profit(trade, target: float) -> float:
        """Invert Freqtrade's net P&L for the supported long, 1x USDT future.

        net = (amount * price * (1 - exit_fee) + funding - open_value) / open_value.
        open_value already includes entry fees. Funding is positive when received.
        """
        if trade.is_short or trade.leverage != 1 or trade.trading_mode != 'futures':
            raise ValueError('ARp stop accounting requires long 1x futures')
        price = (trade.open_trade_value * (1 + target) - (trade.funding_fees or 0.0)) / (
            trade.amount * (1 - trade.fee_close)
        )
        if not np.isfinite(price) or price <= 0:
            raise ValueError('Invalid protective stop price')
        return float(price)

    def _stop_state(self, pair, trade, current_time, *, strict=False):
        """One stop calculation for native stops, gap exits and migration checks.

        Only completed hourly closes advance the peak. Freqtrade persists this small
        state on Trade, and uses the same custom-data API on LocalTrade in backtests.
        The stop-state clock is explicitly hourly; other CLI timeframes are not
        validated variants. Net targets are converted using costs known at that
        hourly update, with the previous protective price retained as a lower bound.
        """
        # Runs on every callback, so it stays cheap: Freqtrade passes tz-aware times and keeps
        # analyzed dates tz-aware UTC. (Per-update copies, to_datetime and validate_data were
        # ~85% of backtest time.)
        hour = pd.Timestamp(current_time).tz_convert('UTC').floor('h')
        step = pd.Timedelta(hours=1)
        old = trade.get_custom_data(self.STOP_STATE_KEY)
        state = dict(old) if old else {
            'peak': float(trade.open_rate),
            'last_candle': (pd.Timestamp(trade.open_date_utc).tz_convert('UTC').floor('h') - step).isoformat(),
            'stop_price': 0.0,
        }
        if state.get('hour') == hour.isoformat():
            return state

        start = pd.Timestamp(state['last_candle']) + step
        end = hour - step
        complete = True
        if start <= end:
            try:
                grid = pd.date_range(start, end, freq=step)
                frame, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                if frame is None or frame.empty:
                    frame = pd.DataFrame({'date': pd.DatetimeIndex([], tz='UTC'), 'close': pd.Series(dtype=float)})
                recent = frame.loc[(frame['date'] >= start) & (frame['date'] <= end)]
                if len(recent) != len(grid):
                    history = self.load_ohlcv_data_df(pair, self.timeframe)
                    # combine normalizes its inputs in place: never touch Freqtrade's cached frame
                    frame = self.combine_dataframes_without_duplicates(history, frame.copy())
                    recent = frame.loc[(frame['date'] >= start) & (frame['date'] <= end)]
                # Only closes define the peak: exactly the hourly grid start..end, valid closes.
                closes = recent['close'].to_numpy(dtype=float)
                dates = recent['date'].to_numpy(dtype='datetime64[ns]')
                if (not np.array_equal(dates, grid.to_numpy(dtype='datetime64[ns]'))
                        or not (np.isfinite(closes) & (closes > 0)).all()):
                    raise ValueError(f'Incomplete or invalid peak history: require {start} through {end}')
                state['peak'] = max(state['peak'], float(recent['close'].max()))
                state['last_candle'] = end.isoformat()
            except Exception as exc:
                if strict:
                    raise
                # Preserve the known peak and native stop; retry history next loop.
                complete = False
                logger.warning('ARp peak update unavailable for %s: %s. Keeping protection.', pair, exc)

        target = -float(self.stop_loss_pc.value)
        peak_profit = state['peak'] / trade.open_rate - 1.0
        if peak_profit > self.tp_pc.value:
            target = max(target, peak_profit - self.tp_pc.value * self.trailing_faction.value)
        state['stop_price'] = max(
            state['stop_price'], float(trade.stop_loss or 0.0),
            self._stop_price_for_profit(trade, target),
        )
        if complete:
            state['hour'] = hour.isoformat()
        if state != old:
            trade.set_custom_data(self.STOP_STATE_KEY, state)
            logger.debug('ARp stop state trade=%s: %s', trade.id, state)
        return state

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit,
                        after_fill=False, **kwargs):
        state = self._stop_state(pair, trade, current_time)
        price = max(state['stop_price'], float(trade.stop_loss or 0.0))
        # An already-crossed target is handled by custom_exit at the available price.
        if current_rate <= price:
            return None
        return stoploss_from_absolute(price, current_rate, is_short=False, leverage=1.0)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        price = self._stop_state(pair, trade, current_time)['stop_price']
        if current_rate <= price and price > float(trade.stop_loss or 0.0):
            return 'arp_stop_crossed'
        return None

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """Attach the stateless AR entry signal; exits use native protective stops."""
        return self.calculate_ar_entries(
            metadata['pair'],
            dataframe,
            window_size_in_days=self.window_train_days.value,
            quantile=self.quantile_thres.value,
            nb_lag=self.nb_lags.value,
        )

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """Enter long whenever the AR model fires; freqtrade enforces max_open_trades."""
        dataframe['enter_long'] = 0
        dataframe.loc[dataframe['ar_entry'] == 1, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """No dataframe-driven exits; custom_exit only catches crossed new stops."""
        dataframe['exit_long'] = 0
        return dataframe
