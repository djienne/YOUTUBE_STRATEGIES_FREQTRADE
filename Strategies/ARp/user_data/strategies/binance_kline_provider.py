import asyncio
import aiohttp
import pandas as pd
from datetime import datetime, timezone, timedelta
import os
import logging
import time
import threading
from typing import List, Optional, Tuple
import argparse
import tempfile
import numpy as np

logger = logging.getLogger(__name__)

class BinanceKlineProvider:
    """
    Download completed Binance USDT-M futures klines and publish validated history.
    Includes per-instance pacing estimates, HTTP retries and bounded pagination;
    it does not coordinate the shared IP budget with other bots.
    """
    
    BASE_URL = "https://fapi.binance.com"
    KLINE_ENDPOINT = "/fapi/v1/klines"
    
    # Defaults for per-instance counters (self assignments shadow these values).
    # The lock is shared, but the request-weight budget is not fleet-wide.
    _request_weight = 0
    _last_reset = time.time()
    _lock = threading.Lock()
    MAX_WEIGHT_PER_MINUTE = 2400
    
    def __init__(self, user_data_dir: Optional[str] = None):
        self._user_data_dir = user_data_dir
        
    async def _check_rate_limit(self, weight: int = 2):
        """
        Reserve estimated weight for this instance and wait at its local ceiling.
        """
        # We need to use the lock for thread safety when updating shared state
        with self._lock:
            current_time = time.time()
            
            # Reset counter if minute has passed
            if current_time - self._last_reset > 60:
                self._request_weight = 0
                self._last_reset = current_time
                
            self._request_weight += weight
            
            should_wait = False
            wait_time = 0
            
            if self._request_weight >= self.MAX_WEIGHT_PER_MINUTE:
                wait_time = 60 - (current_time - self._last_reset) + 1
                should_wait = True
                # Reset state assuming we will wait
                self._request_weight = 0
                self._last_reset = time.time() + wait_time

        # Sleep outside the lock to avoid blocking other threads
        if should_wait and wait_time > 0:
            logger.warning(f"Rate limit approaching. Waiting {wait_time:.2f}s...")
            await asyncio.sleep(wait_time)

    async def fetch_klines_chunk(self, session: aiohttp.ClientSession, symbol: str, interval: str, 
                               start_time: int, end_time: Optional[int] = None, limit: int = 1500) -> List[list]:
        """
        Fetch a single chunk of klines.
        """
        # Reserve weight 10 for the default limit=1500 (conservative for smaller chunks).
        # This local estimate is per chunk call, not per retry or across the bot fleet.
        await self._check_rate_limit(weight=10)
        
        params = {
            "symbol": symbol.replace("/", "").replace(":", ""), # Ensure format like BTCUSDT
            "interval": interval,
            "startTime": start_time,
            "limit": limit
        }
        if end_time:
            params["endTime"] = end_time
            
        retries = 3
        for attempt in range(retries):
            try:
                async with session.get(f"{self.BASE_URL}{self.KLINE_ENDPOINT}", params=params) as response:
                    if response.status == 200:
                        return await response.json()
                    elif response.status == 429:
                        retry_after = int(response.headers.get("Retry-After", 60))
                        logger.warning(f"Rate limit hit (429). Sleeping for {retry_after}s.")
                        await asyncio.sleep(retry_after)
                        continue
                    elif response.status >= 500:
                        logger.warning(f"Server error {response.status}. Retrying {attempt+1}/{retries}...")
                        await asyncio.sleep(2 ** attempt)
                        continue
                    else:
                        text = await response.text()
                        logger.error(f"Error fetching data: {response.status} - {text}")
                        raise RuntimeError(f"Kline request failed: HTTP {response.status}")
            except Exception as e:
                logger.error(f"Exception fetching klines: {e}")
                if attempt == retries - 1:
                    raise
                await asyncio.sleep(1)
        raise RuntimeError("Kline request exhausted retries")

    async def fetch_klines_async(self, symbol: str, interval: str, start_ts_ms: int, end_ts_ms: int) -> pd.DataFrame:
        """
        Fetch completed candles in [start_ts_ms, end_ts_ms), with UTC-naive dates.
        Clamp the exclusive end to the last closed interval. An empty first response
        may represent pre-listing history; an interrupted nonempty range raises.
        """
        klines = []
        current_start = start_ts_ms
        step_ms = int(pd.Timedelta(self._pandas_interval(interval)).total_seconds() * 1000)
        # end is exclusive: never publish the candle still forming at the cutoff.
        end_ts_ms = min(end_ts_ms, int(time.time() * 1000))
        end_ts_ms -= end_ts_ms % step_ms
        if current_start >= end_ts_ms:
            return pd.DataFrame(columns=['date', 'open', 'high', 'low', 'close', 'volume'])
        
        # Normalize symbol if needed (remove / for API)
        api_symbol = symbol.replace("/", "").replace(":", "")
        
        logger.info(f"Starting download for {symbol} ({interval}) from {pd.to_datetime(start_ts_ms, unit='ms')} to {pd.to_datetime(end_ts_ms, unit='ms')}")
        
        async with aiohttp.ClientSession() as session:
            while current_start < end_ts_ms:
                # Fetch chunk
                chunk = await self.fetch_klines_chunk(
                    session, api_symbol, interval, current_start,
                    end_time=end_ts_ms - 1, limit=1500,
                )
                
                if not chunk:
                    if not klines:
                        # A requested backfill may precede the contract's listing.
                        return pd.DataFrame(columns=['date', 'open', 'high', 'low', 'close', 'volume'])
                    raise RuntimeError(f"Incomplete kline response at {current_start}")
                    
                klines.extend(chunk)
                
                # Update start time for next chunk (last close time + 1ms)
                last_open_time = chunk[-1][0]
                last_close_time = chunk[-1][6]
                
                if last_open_time < current_start or last_close_time + 1 <= current_start:
                    raise RuntimeError("Kline pagination did not advance")
                current_start = last_close_time + 1
                if current_start >= end_ts_ms:
                    break
                    
                # Spacing between chunks. Latency is not critical, so keep this generous to
                # stay well under exchange limits during long backfills.
                await asyncio.sleep(0.5)

        if not klines:
            logger.warning(f"No data fetched for {symbol}")
            return pd.DataFrame()

        # Convert to DataFrame
        # Response format: [Open time, Open, High, Low, Close, Volume, Close time, ...]
        df = pd.DataFrame(klines, columns=[
            "open_time", "open", "high", "low", "close", "volume", 
            "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"
        ])
        
        # Select and rename columns
        df = df[["open_time", "open", "high", "low", "close", "volume"]]
        df.columns = ["date", "open", "high", "low", "close", "volume"]
        
        # Convert types
        df["date"] = pd.to_datetime(df["date"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
            
        # Filter by requested range (API might return a bit more)
        df = df[(df["date"] >= pd.to_datetime(start_ts_ms, unit="ms")) & 
                (df["date"] < pd.to_datetime(end_ts_ms, unit="ms"))]
        
        # Drop duplicates
        df = df.drop_duplicates(subset=["date"], keep='last').sort_values("date").reset_index(drop=True)
        
        # Validate data
        self.validate_data(df, interval)
        if df.empty or df['date'].iloc[-1].value // 1_000_000 != end_ts_ms - step_ms:
            raise ValueError("Download does not reach the last completed candle")
        
        logger.info(f"Downloaded {len(df)} candles for {symbol}")
        return df

    @staticmethod
    def _pandas_interval(interval: str) -> str:
        unit = {'m': 'min', 'h': 'h', 'd': 'D', 'w': 'W'}[interval[-1]]
        return f'{int(interval[:-1])}{unit}'

    @classmethod
    def validate_data(cls, df: pd.DataFrame, interval: str):
        """Reject invalid observations; sorting or filling here would hide bad input."""
        if df.empty:
            raise ValueError("Empty candle history")
        dates = pd.to_datetime(df['date'], utc=True)
        step = pd.Timedelta(cls._pandas_interval(interval))
        if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
            raise ValueError("Candle timestamps must be unique and increasing")
        if (dates.astype('int64') % step.value).any() or dates.diff().iloc[1:].ne(step).any():
            raise ValueError("Candle timestamps contain gaps or are off the timeframe grid")
        prices = df[['open', 'high', 'low', 'close']]
        if (not np.isfinite(df[['open', 'high', 'low', 'close', 'volume']].to_numpy()).all()
                or prices.le(0).any().any() or df['volume'].lt(0).any()
                or df['high'].lt(prices.max(axis=1)).any()
                or df['low'].gt(prices.min(axis=1)).any()):
            raise ValueError("Invalid OHLCV values")


    def download_data(self, symbol: str, interval: str, start_date: datetime, end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Synchronous wrapper for fetching data.
        """
        if end_date is None:
            end_date = datetime.now(timezone.utc)
            
        start_ts = int(start_date.timestamp() * 1000)
        end_ts = int(end_date.timestamp() * 1000)
        
        return asyncio.run(self.fetch_klines_async(symbol, interval, start_ts, end_ts))


    def get_custom_data_path(self, symbol: str, timeframe: str) -> str:
        """
        Get the path for the custom data file.
        Creates the directory if it doesn't exist.
        Resolution uses an explicit user-data directory, then environment overrides,
        then the strategy-location fallback; it does not always use the current directory.
        """
        # Normalize symbol
        safe_symbol = symbol.replace('/', '_').replace(':', '_')

        user_data_dir = self._resolve_user_data_dir()

        # Target: user_data/data/custom/arp
        target_dir = os.path.join(user_data_dir, "data", "custom", "arp")
        os.makedirs(target_dir, exist_ok=True)
        
        return os.path.join(target_dir, f"{safe_symbol}-{timeframe}.feather")

    def _resolve_user_data_dir(self) -> str:
        if self._user_data_dir:
            return self._resolve_user_data_dir_path(self._user_data_dir)

        env_dir = (
            os.environ.get("FREQTRADE_USER_DATA_DIR")
            or os.environ.get("FT_USERDATA_DIR")
            or os.environ.get("FT_USERDATA")
        )
        if env_dir:
            return self._resolve_user_data_dir_path(env_dir)

        # This script is typically in user_data/strategies/.
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)

        if os.path.basename(parent_dir) == "user_data":
            return parent_dir

        fallback = os.path.join(parent_dir, "user_data")
        if os.path.isdir(fallback):
            return fallback

        return parent_dir

    def _resolve_user_data_dir_path(self, path: str) -> str:
        if os.path.isabs(path):
            return os.path.abspath(path)
        return os.path.abspath(os.path.join(self._strategy_root(), path))

    def _strategy_root(self) -> str:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        user_data_dir = os.path.dirname(script_dir)
        if os.path.basename(user_data_dir) == "user_data":
            return os.path.dirname(user_data_dir)
        return user_data_dir

    def save_data(self, df: pd.DataFrame, path: str):
        """
        Atomically replace the Feather file; callers must validate the frame first.
        """
        # Ensure directory exists (redundant check but safe)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Readers see either the previous complete history or the validated replacement.
        fd, staged = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.feather.tmp')
        os.close(fd)
        try:
            df.reset_index(drop=True).to_feather(staged)
            os.replace(staged, path)
        finally:
            if os.path.exists(staged):
                os.unlink(staged)
        logger.info(f"Saved data to {path}")

    def download_and_save(self, symbol: str, timeframe: str, start_date: datetime) -> pd.DataFrame:
        """
        Refresh through the last completed interval and atomically publish the merge.
        New rows replace stored duplicates. Failed/empty forward requests, gaps or
        invalid values raise before replacement. Existing invalid interior history
        is not automatically repaired by a forward-only refresh.
        """
        path = self.get_custom_data_path(symbol, timeframe)
        cutoff = pd.Timestamp.now(tz='UTC').floor(self._pandas_interval(timeframe))
        existing_df = pd.DataFrame()
        
        if os.path.exists(path):
            try:
                existing_df = pd.read_feather(path)
                if not existing_df.empty:
                    # Normalize to UTC-naive to avoid tz-aware comparisons
                    existing_df['date'] = pd.to_datetime(existing_df['date'], utc=True).dt.tz_convert(None)
            except Exception as e:
                raise ValueError(f"Cannot safely refresh unreadable history {path}") from e

        new_dfs = []
        
        # Ensure start_date is timezone-aware UTC for API calls
        if start_date.tzinfo is None:
            start_date = start_date.replace(tzinfo=timezone.utc)
            
        if not existing_df.empty:
            # Existing data dates are likely naive UTC (from pd.to_datetime(unit='ms'))
            min_date = existing_df['date'].min()
            max_date = existing_df['date'].max()
            
            # Convert start_date to naive UTC for comparison with dataframe
            start_date_naive = start_date.astimezone(timezone.utc).replace(tzinfo=None)
            
            # 1. Backfill if requested start is earlier than existing data
            if start_date_naive < min_date:
                logger.info(f"Backfilling data for {symbol} from {start_date_naive} to {min_date}")
                # We pass aware dates to download_data
                df_back = self.download_data(symbol, timeframe, start_date, min_date.replace(tzinfo=timezone.utc))
                if not df_back.empty:
                    new_dfs.append(df_back)
            
            # 2. Update forward from max_date
            # Only update if max_date is older than "now" (minus some buffer)
            # But simpler to just ask for data since max_date.
            logger.info(f"Checking for new data for {symbol} since {max_date}")
            df_forward = self.download_data(symbol, timeframe, max_date.replace(tzinfo=timezone.utc), cutoff.to_pydatetime())
            if df_forward.empty:
                raise ValueError("Empty forward refresh")
            if not df_forward.empty:
                new_dfs.append(df_forward)
                
            if new_dfs:
                # Combine all parts
                full_df = pd.concat([existing_df] + new_dfs)
            else:
                full_df = existing_df
                logger.info(f"Data for {symbol} is already up to date.")
                
        else:
            # No existing data, download all
            logger.info(f"Downloading full history for {symbol} from {start_date}")
            full_df = self.download_data(symbol, timeframe, start_date, cutoff.to_pydatetime())

        if full_df.empty:
            raise ValueError("Empty download; existing history was not replaced")

        # Deduplicate and Sort
        if not full_df.empty:
            # Drop duplicates based on date
            full_df = full_df.drop_duplicates(subset=['date'], keep='last').sort_values('date').reset_index(drop=True)
            cutoff = cutoff.tz_localize(None)
            full_df = full_df.loc[full_df['date'] < cutoff].reset_index(drop=True)
            
            # Final validation
            self.validate_data(full_df, timeframe)
            if full_df['date'].iloc[-1] != cutoff - pd.Timedelta(self._pandas_interval(timeframe)):
                raise ValueError("Refresh did not reach the last completed candle")
            
            self.save_data(full_df, path)
            
        return full_df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description='Download Binance Futures Kline Data')
    parser.add_argument('symbol', type=str, help='Trading pair (e.g. BTC/USDT)')
    parser.add_argument('timeframe', type=str, help='Timeframe (e.g. 1h)')
    parser.add_argument('--start-date', type=str, default='2019-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--days', type=int, help='Days of history to download (overrides start-date if provided)')
    
    args = parser.parse_args()
    
    provider = BinanceKlineProvider()
    
    if args.days:
        start_date = datetime.now(timezone.utc) - timedelta(days=args.days)
    else:
        try:
            start_date = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        except ValueError:
            print(f"Error: Invalid date format {args.start_date}. Use YYYY-MM-DD.")
            exit(1)
    
    print(f"Downloading {args.symbol} {args.timeframe} data from {start_date}...")
    try:
        df = provider.download_and_save(args.symbol, args.timeframe, start_date)
        print(f"Successfully downloaded and saved {len(df)} candles.")
    except Exception as e:
        print(f"Error: {e}")
        raise SystemExit(1)

