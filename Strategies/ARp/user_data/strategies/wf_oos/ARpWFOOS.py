"""Walk-forward out-of-sample replay: ARp whose parameters switch at each WFO period boundary.

walk_forward.py runs ONE continuous backtest of this class over all OOS periods, so an open
trade carries across a boundary exactly as in the dry-run bot when the refit container replaces
ARp.json. It copies this file, ARp.py and the kline provider into the run directory, next to
wf_schedule.json: [{"start": iso, "end": iso, "params": {...} | null, ...}, ...] with contiguous
[start, end) ranges. Kept in a subdirectory so the live bot's strategy search never loads it.
"""
import json
from pathlib import Path

import pandas as pd

from ARp import ARp


def load_schedule(path: Path) -> list:
    if not path.is_file():
        return []
    return [dict(seg, start=pd.Timestamp(seg['start']), end=pd.Timestamp(seg['end']))
            for seg in json.loads(path.read_text(encoding='utf-8'))]


class ARpWFOOS(ARp):
    schedule = load_schedule(Path(__file__).with_name('wf_schedule.json'))

    def bot_loop_start(self, current_time, **kwargs) -> None:
        """Apply the period's parameters before Freqtrade handles this candle's entries/exits."""
        now = pd.Timestamp(current_time)
        for seg in self.schedule:
            if seg['params'] and seg['start'] <= now < seg['end']:
                for name, value in seg['params'].items():
                    getattr(self, name).value = value
        super().bot_loop_start(current_time, **kwargs)

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """Entry signals of each period computed with that period's parameters (causal)."""
        out = dataframe.copy()
        out['ar_entry'] = 0
        dates = pd.to_datetime(out['date'], utc=True)
        for seg in self.schedule:
            rows = (dates >= seg['start']) & (dates < seg['end'])
            if seg['params'] and rows.any():
                p = seg['params']
                part = self.calculate_ar_entries(
                    metadata['pair'], dataframe.loc[rows],
                    window_size_in_days=p['window_train_days'],
                    quantile=p['quantile_thres'], nb_lag=p['nb_lags'],
                )
                out.loc[rows, 'ar_entry'] = part['ar_entry'].to_numpy()
        return out
