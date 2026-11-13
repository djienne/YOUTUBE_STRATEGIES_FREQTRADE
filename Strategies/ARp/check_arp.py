"""Small correctness checks, not a backtester. Run in the production Docker image.

From the project root (one line):
docker compose run --rm --no-deps -v "${PWD}:/workspace:ro" --entrypoint python freqtrade /workspace/check_arp.py --history /freqtrade/user_data/data/custom/arp/BTC_USDT-1h.feather
Trade execution/performance is tested separately with `freqtrade backtesting`.
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
from freqtrade.enums import TradingMode
from freqtrade.persistence import LocalTrade
from freqtrade.persistence.custom_data import CustomDataWrapper
from freqtrade.resolvers import StrategyResolver

ROOT = Path(__file__).parent
STRATEGIES = ROOT / 'user_data/strategies'
sys.path[:0] = [str(ROOT), str(STRATEGIES), str(ROOT / 'user_data/hyperopts')]
from ARp import ARp
from BestHyperOptLoss import BestHyperOptLoss
from binance_kline_provider import BinanceKlineProvider
import walk_forward

PAIR = 'BTC/USDT:USDT'


def candles(closes, start='2026-01-01', freq='h'):
    values = np.asarray(closes, dtype=float)
    return pd.DataFrame({'date': pd.date_range(start, periods=len(values), freq=freq, tz='UTC'),
                         'open': values, 'high': values * 1.1, 'low': values * .9,
                         'close': values, 'volume': 1.0})


def strategy(frame, mode='backtest', name='ARp', path=STRATEGIES):
    obj = StrategyResolver.load_strategy({
        'strategy': name, 'strategy_path': str(path),
        'runmode': mode, 'trading_mode': 'futures', 'user_data_dir': Path('/freqtrade/user_data'),
    })
    obj.dp = SimpleNamespace(get_analyzed_dataframe=lambda *a: (frame, None))
    obj.load_ohlcv_data_df = lambda *a: frame.copy()
    obj.bot_loop_start(pd.Timestamp('2026-01-01', tz='UTC'))
    return obj


def trade(ident=1):
    return LocalTrade(id=ident, pair=PAIR, open_rate=100., amount=10., stake_amount=1000.,
                      open_date=pd.Timestamp('2026-01-01T00:00:23Z').to_pydatetime(),
                      fee_open=.001, fee_close=.001, funding_fees=0., is_short=False,
                      leverage=1., trading_mode=TradingMode.FUTURES, is_open=True,
                      price_precision=.1, precision_mode_price=4)


class Checks(unittest.TestCase):
    def setUp(self):
        CustomDataWrapper.use_db = False
        CustomDataWrapper.reset_custom_data()

    def test_refresh_and_failed_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = BinanceKlineProvider(tmp)
            end = pd.Timestamp.now(tz='UTC').floor('h')
            old = candles([100, 101], end - pd.Timedelta(hours=2))
            old['date'] = old.date.dt.tz_localize(None)
            path = provider.get_custom_data_path('BTC/USDT', '1h')
            provider.save_data(old, path)
            corrected = old.iloc[-1:].copy()
            corrected['close'] = 105.
            start = old.date.iloc[0].to_pydatetime()
            with patch.object(provider, 'download_data', return_value=corrected):
                result = provider.download_and_save('BTC/USDT', '1h', start)
            self.assertEqual(result.close.iloc[-1], 105.)
            before = Path(path).read_bytes()
            for failure in (RuntimeError('offline'), None):
                with patch.object(provider, 'download_data', side_effect=failure,
                                  return_value=old.iloc[:0]):
                    with self.assertRaises((RuntimeError, ValueError)):
                        provider.download_and_save('BTC/USDT', '1h', start)
                self.assertEqual(Path(path).read_bytes(), before)
            with patch.object(pd.DataFrame, 'to_feather', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError):
                    provider.save_data(corrected, path)
            self.assertEqual(Path(path).read_bytes(), before)

    def test_bad_observations(self):
        good = candles([100, 101, 102])
        BinanceKlineProvider.validate_data(good, '1h')
        bad_frames = [good.iloc[[0, 2]], good.iloc[[0, 0, 1]], good.iloc[::-1]]
        for column, value in [('close', np.inf), ('low', -1), ('volume', -1), ('high', 10)]:
            bad = good.copy()
            bad.loc[1, column] = value
            bad_frames.append(bad)
        for bad in bad_frames:
            with self.assertRaises(ValueError):
                BinanceKlineProvider.validate_data(bad, '1h')

    def test_download_boundary_and_partial_response(self):
        provider = BinanceKlineProvider()
        start = int(pd.Timestamp('2026-01-01', tz='UTC').timestamp() * 1000)
        hour = 3_600_000
        rows = [[start+i*hour, '100', '101', '99', '100', '1', start+(i+1)*hour-1,
                 '0', 0, '0', '0', '0'] for i in range(3)]
        with patch.object(provider, 'fetch_klines_chunk', new=AsyncMock(return_value=rows)) as fetch:
            result = asyncio.run(provider.fetch_klines_async('BTC/USDT', '1h', start, start+2*hour+100))
            self.assertEqual(len(result), 2)  # unfinished third candle excluded
            self.assertEqual(fetch.call_args.kwargs['end_time'], start+2*hour-1)
        with patch.object(provider, 'fetch_klines_chunk', new=AsyncMock(side_effect=[rows[:1], []])):
            with self.assertRaises(RuntimeError):
                asyncio.run(provider.fetch_klines_async('BTC/USDT', '1h', start, start+2*hour))

    def test_http_errors_raise(self):
        for status in (400, 429, 500):
            response = SimpleNamespace(status=status, headers={'Retry-After': '0'},
                                       text=AsyncMock(return_value='test error'))
            context = AsyncMock()
            context.__aenter__.return_value = response
            session = SimpleNamespace(get=lambda *a, **kw: context)
            with patch('binance_kline_provider.asyncio.sleep', new=AsyncMock()):
                with self.assertRaises(RuntimeError):
                    asyncio.run(BinanceKlineProvider().fetch_klines_chunk(session, 'BTCUSDT', '1h', 0))

    def test_net_stop_accounting_and_hyperopt_parameter(self):
        obj = strategy(candles([100]))
        pos = trade()
        for funding in (-12., 0., 8.):
            pos.funding_fees = funding
            for target in (-.10, .20709333):
                price = obj._stop_price_for_profit(pos, target)
                self.assertAlmostEqual(pos.calc_profit_ratio(price), target, places=8)
        obj.stop_loss_pc.value = .17
        obj.bot_loop_start(pd.Timestamp('2026-01-01', tz='UTC'))
        self.assertEqual(obj.stoploss, -.17)

    def test_peak_entry_hour_truncation_restart_and_outage(self):
        frame = candles([125.] + [108.] * 1100)
        obj = strategy(frame)
        pos = trade()
        # A forming entry candle must not arm the trail.
        before = obj._stop_state(PAIR, pos, pd.Timestamp('2026-01-01T00:30Z'), strict=True)
        self.assertEqual(before['peak'], 100.)
        first = obj._stop_state(PAIR, pos, pd.Timestamp('2026-01-01T01:00Z'), strict=True)
        self.assertEqual(first['peak'], 125.)
        full = obj._stop_state(PAIR, pos, frame.date.iloc[-1] + pd.Timedelta(hours=1), strict=True)
        self.assertEqual(full['peak'], 125.)
        restarted = strategy(frame.tail(1000).copy())
        restarted.load_ohlcv_data_df = lambda *a: (_ for _ in ()).throw(RuntimeError('offline'))
        now = frame.date.iloc[-1] + pd.Timedelta(hours=2)
        held = restarted._stop_state(PAIR, pos, now)
        self.assertEqual(held['peak'], 125.)
        self.assertGreaterEqual(held['stop_price'], full['stop_price'])
        with self.assertRaises(RuntimeError):
            restarted._stop_state(PAIR, trade(2), now, strict=True)
        # A duplicated hour hiding a missing one, or an invalid close, must not move the peak.
        dup, nan = frame.copy(), frame.copy()
        dup.loc[5, 'date'] = dup.loc[4, 'date']
        nan.loc[5, 'close'] = np.nan
        for broken in (dup, nan):
            with self.assertRaises(ValueError):
                strategy(broken)._stop_state(PAIR, trade(3), frame.date.iloc[10], strict=True)

    def test_native_intracandle_stop_and_gap(self):
        obj = strategy(candles([100]))
        pos = trade()
        now = pd.Timestamp('2026-01-01T00:01Z').to_pydatetime()
        obj.ft_stoploss_adjust(100., pos, now, pos.calc_profit_ratio(100.), 0, after_fill=True)
        self.assertGreaterEqual(pos.calc_profit_ratio(pos.stop_loss), -.10)
        self.assertLess(pos.calc_profit_ratio(pos.stop_loss), -.099)
        exits = obj.should_exit(pos, 100., now, enter=False, exit_=False, low=85., high=105.)
        self.assertTrue(exits, 'Native stop must detect an intraminute breach even when open=100')
        pos2 = trade(2)
        pos2.adjust_stop_loss(100., -.85, initial=True)  # inherited pre-cutover stop
        self.assertEqual(obj.custom_exit(PAIR, pos2, now, 80., -.20), 'arp_stop_crossed')

    def test_stop_price_independent_of_callback_rate_and_history_window(self):
        frame = candles([125., 135., 130., 129.])
        backtest, live = strategy(frame), strategy(frame, 'dry_run')
        bt, paper = trade(20), trade(21)
        for n in range(1, 5):
            now = frame.date.iloc[n-1] + pd.Timedelta(hours=1)
            # Backtest gets a longer frame and the candle high; dry-run gets a sampled quote.
            live.dp = SimpleNamespace(get_analyzed_dataframe=lambda *a, n=n: (frame.iloc[:n].tail(2), None))
            bt.funding_fees = paper.funding_fees = -float(n)
            backtest.ft_stoploss_adjust(150., bt, now, bt.calc_profit_ratio(150.), 0)
            live.ft_stoploss_adjust(140., paper, now, paper.calc_profit_ratio(140.), 0)
            self.assertAlmostEqual(bt.stop_loss, paper.stop_loss, places=8)
            self.assertEqual(bt.get_custom_data(ARp.STOP_STATE_KEY), paper.get_custom_data(ARp.STOP_STATE_KEY))

    def test_causal_batch_and_sequential_entries(self):
        rng = np.random.default_rng(17)
        frame = candles(100*np.exp(np.cumsum(rng.normal(0, .01, 600))))
        obj = strategy(frame)
        params = dict(window_size_in_days=7, quantile=.786, nb_lag=5)
        caller = frame.tail(80).copy()
        batch = obj.calculate_ar_entries(PAIR, caller, **params)
        for idx in (0, 20, 40, 79):
            prefix = caller.iloc[:idx+1].copy()
            live = strategy(frame, 'dry_run')
            # Stored future candles exist, but cannot alter past signals.
            actual = live.calculate_ar_entries(PAIR, prefix, **params)
            self.assertEqual(actual.ar_entry.iloc[-1], batch.ar_entry.iloc[idx])
        shorter = strategy(frame.iloc[37:].copy())
        again = shorter.calculate_ar_entries(PAIR, caller, **params)
        self.assertEqual(batch.ar_entry.tolist(), again.ar_entry.tolist())
        changed = frame.copy()
        changed.loc[changed.index > 540, ['open', 'high', 'low', 'close']] *= 10
        past = caller.iloc[:21].copy()
        result = strategy(changed).calculate_ar_entries(PAIR, past, **params)
        self.assertEqual(result.ar_entry.tolist(), batch.ar_entry.iloc[:21].tolist())
        short = strategy(frame.tail(100).copy())
        self.assertEqual(short.calculate_ar_entries(PAIR, caller, **params).ar_entry.sum(), 0)

    def test_hot_reload_of_parameter_file(self):
        obj = strategy(candles([100]), 'dry_run')
        now = pd.Timestamp('2026-01-01', tz='UTC')
        good = dict(window_train_days=100, quantile_thres=.8, nb_lags=4,
                    stop_loss_pc=.07, tp_pc=.05, trailing_faction=.3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ARp.json'
            # The resolver's module object is not sys.modules['ARp']: patch the method's globals.
            with patch.dict(type(obj)._reload_param_file.__globals__, {'PARAM_FILE': path}):
                bad = (dict(good, stop_loss_pc=.5), dict(good, nb_lags=4.5), dict(good, tp_pc='0.1'))
                for n, buy in enumerate((good,) + bad):
                    path.write_text(json.dumps({'params': {'buy': buy}}))
                    os.utime(path, ns=(n * 10**9, n * 10**9))
                    obj.bot_loop_start(now)
                    # the valid file is applied; out-of-range and non-integer ones are ignored
                    self.assertEqual({k: getattr(obj, k).value for k in good}, good)
                    self.assertEqual(obj.stoploss, -.07)

    def test_walk_forward_selection(self):
        ranges = {k: (getattr(ARp, k).low, getattr(ARp, k).high) for k in walk_forward.PARAM_KEYS}
        self.assertEqual(ranges, walk_forward.PARAM_RANGES)
        self.assertEqual(ARp.startup_candle_count, walk_forward.STARTUP_CANDLES)
        base = dict(quantile_thres=.9, nb_lags=5, stop_loss_pc=.1, tp_pc=.1, trailing_faction=.5)
        metrics = dict(total_trades=30, profit_total=.2, profit_factor=2., max_drawdown_account=.1, losses=3)
        epochs = [dict(loss=-1. - i, results_metrics=metrics,
                       params_dict=dict(base, window_train_days=w, nb_lags=3 if w == 320 else 5))
                  for i, w in enumerate((300, 310, 320, 330, 340, 350, 360))]
        # Zero-loss epoch: Freqtrade reports PF 0.0, the filter must still accept it.
        epochs.append(dict(loss=-.5, params_dict=dict(base, window_train_days=345),
                           results_metrics=dict(metrics, profit_factor=0., losses=0)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'epochs.fthypt'
            path.write_text('\n'.join(json.dumps(e) for e in epochs))
            params, members = walk_forward.select_params(walk_forward.parse_fthypt(str(path)), 20)
        # All 8 cluster (zero-loss epoch included). The coordinate-wise median (335 days, 5 lags)
        # was never evaluated; the medoid is the evaluated epoch at 340 days.
        self.assertEqual((members, params), (8, dict(base, window_train_days=340)))
        seg = walk_forward.build_segments(pd.Timestamp('2022-01-01').date(),
                                          pd.Timestamp('2026-09-28').date(), 12, 2)[-1]
        self.assertEqual((str(seg['train_start']), str(seg['oos_start'])), ('2025-09-01', '2026-09-01'))

    def test_loss_drawdown_floor(self):
        def score(worst):
            dates = pd.date_range('2026-01-01', periods=40, freq='D', tz='UTC')
            ratio = np.where(np.arange(40) % 2, .01, .02)
            ratio[5] = worst
            results = pd.DataFrame({'close_date': dates, 'profit_ratio': ratio, 'profit_abs': ratio * 1000})
            return BestHyperOptLoss.hyperopt_loss_function(
                results=results, trade_count=40, min_date=dates[0], max_date=dates[-1],
                config={'dry_run_wallet': 1000})
        no_dd, tiny_dd = score(.01), score(-.001)
        # Was 50 (worst) without drawdown and about -1e3 with a 0.1% drawdown.
        self.assertLess(no_dd, 0)
        self.assertAlmostEqual(tiny_dd / no_dd, 1, delta=.25)

    def test_oos_replay_switches_parameters_at_boundaries(self):
        rng = np.random.default_rng(17)
        frame = candles(100 * np.exp(np.cumsum(rng.normal(0, .01, 900))))
        obj = strategy(frame, name='ARpWFOOS', path=STRATEGIES / 'wf_oos')
        common = dict(tp_pc=.1, trailing_faction=.5)
        first = dict(common, window_train_days=7, quantile_thres=.75, nb_lags=3, stop_loss_pc=.05)
        second = dict(common, window_train_days=10, quantile_thres=.9, nb_lags=5, stop_loss_pc=.2)
        start, cut, end = frame.date.iloc[600], frame.date.iloc[750], frame.date.iloc[-1] + pd.Timedelta(hours=1)
        obj.schedule = [dict(start=start, end=cut, params=first), dict(start=cut, end=end, params=second)]
        out = obj.populate_indicators(frame.copy(), {'pair': PAIR})
        self.assertEqual(out.ar_entry[frame.date < start].sum(), 0)
        for seg in obj.schedule:
            rows = (frame.date >= seg['start']) & (frame.date < seg['end'])
            p = seg['params']
            alone = obj.calculate_ar_entries(PAIR, frame[rows], window_size_in_days=p['window_train_days'],
                                             quantile=p['quantile_thres'], nb_lag=p['nb_lags'])
            self.assertGreater(alone.ar_entry.sum(), 0)
            self.assertEqual(out.ar_entry[rows].tolist(), alone.ar_entry.tolist())
        obj.bot_loop_start(cut - pd.Timedelta(minutes=1))
        self.assertEqual((obj.stoploss, obj.nb_lags.value), (-.05, 3))
        obj.bot_loop_start(cut)
        self.assertEqual((obj.stoploss, obj.nb_lags.value), (-.2, 5))

    def test_marked_to_market_equity(self):
        closes = pd.Series([100., 90., 120., 110.],
                           index=pd.date_range('2026-01-01 01:00', periods=4, freq='h', tz='UTC'))
        trades = pd.DataFrame([{'open_date': '2026-01-01 00:00:00+00:00', 'close_date': '2026-01-01 03:00:00+00:00',
                                'open_rate': 100., 'amount': 10., 'fee_open': .001, 'profit_abs': 180.}])
        equity = walk_forward.mtm_equity(trades, closes, 1000.)
        # held: 1000 + 10*(close-100) - 1 entry fee; realized from the exit on
        self.assertEqual(equity.tolist(), [999., 899., 1180., 1180.])


def real_history_check(path):
    frame = pd.read_feather(path)
    frame['date'] = pd.to_datetime(frame.date, utc=True)
    BinanceKlineProvider.validate_data(frame, '1h')
    params = dict(window_size_in_days=549, quantile=.786, nb_lag=5)
    caller = frame.tail(48).copy()
    batch = strategy(frame).calculate_ar_entries(PAIR, caller, **params)
    for end in (12, 24, 36, 48):
        prefix = caller.iloc[:end].copy()
        live = strategy(frame, 'dry_run').calculate_ar_entries(PAIR, prefix, **params)
        assert live.ar_entry.tolist() == batch.ar_entry.iloc[:end].tolist()
    print(json.dumps({'real_history_rows': len(frame), 'compared_candles': 48,
                      'entry_signals': int(batch.ar_entry.sum()), 'mismatches': 0}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.history:
        real_history_check(args.history)
