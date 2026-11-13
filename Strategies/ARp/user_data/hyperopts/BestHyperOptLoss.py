"""Legacy hyperopt objective combining wallet-relative profit, realized drawdown and Sharpe."""
import math
from datetime import datetime

from pandas import DataFrame, date_range
from freqtrade.data.metrics import calculate_underwater
from freqtrade.optimize.hyperopt import IHyperOptLoss
from typing import Dict

DD_FLOOR = 0.05  # lower bound of ARp's stop_loss_pc search range


def calc_sharpe(results: DataFrame, min_date: datetime, max_date: datetime) -> float:
    """Annualize daily sums of closed-trade ratios after a 0.0005 per-trade haircut.

    Zero-fill days with no exits and use sqrt(365). This is not marked-to-market
    account Sharpe: open-position returns and changing stake weights are omitted.
    Adds a profit_ratio_after_slippage column to the supplied results dataframe.
    """
    resample_freq = '1D'
    slippage_per_trade_ratio = 0.0005
    days_in_year = 365
    annual_risk_free_rate = 0.0
    risk_free_rate = annual_risk_free_rate / days_in_year

    # apply slippage per trade to profit_ratio
    results.loc[:, 'profit_ratio_after_slippage'] = \
        results['profit_ratio'] - slippage_per_trade_ratio

    # create the index within the min_date and end max_date
    t_index = date_range(start=min_date, end=max_date, freq=resample_freq,
                            normalize=True)

    sum_daily = (
        results.resample(resample_freq, on='close_date').agg(
            {"profit_ratio_after_slippage": 'sum'}).reindex(t_index).fillna(0)
    )

    total_profit = sum_daily["profit_ratio_after_slippage"] - risk_free_rate
    expected_returns_mean = total_profit.mean()
    up_stdev = total_profit.std()

    if up_stdev != 0:
        sharp_ratio = expected_returns_mean / up_stdev * math.sqrt(days_in_year)
    else:
        # Define high (negative) sharpe ratio to be clear that this is NOT optimal.
        sharp_ratio = -20.
    
    return sharp_ratio

class BestHyperOptLoss(IHyperOptLoss):
    """
    Score profit / drawdown-compensation * close-date Sharpe, with lower being better.
    Realized drawdown is floored at DD_FLOOR; >=100% realized drawdown gets the fixed
    score 50. Losing or nonpositive-Sharpe candidates receive a positive penalty; ordinary
    profitable, positive-Sharpe candidates receive a negative score. These realized
    statistics do not measure the full intratrade risk of long-held positions.
    Profit >=200 times the initial wallet also receives the fixed score 50.
    """

    @staticmethod
    def hyperopt_loss_function(results: DataFrame, trade_count: int,
                               min_date: datetime, max_date: datetime, config: Dict,
                               *args, **kwargs) -> float:
        """
        Objective function, returns smaller number for better results.
        """

        total_profit2 = results['profit_abs'].sum()

        try:
            drawdown_df = calculate_underwater(
                results,
                value_col='profit_abs',
                starting_balance=config['dry_run_wallet']
            )
            max_relative_drawdown = max(drawdown_df['drawdown_relative'])  # fraction: 1 = 100%
        except ValueError:
            max_relative_drawdown = 0

        starting_balance = float(config['dry_run_wallet'])

        profit_pc = total_profit2/starting_balance  # wallet-return fraction; can exceed 1

        # Return a fixed penalty for >=100% realized drawdown; avoid division by zero.
        if max_relative_drawdown >= 1.0:
            return 50

        # Floor the drawdown at the smallest stop_loss_pc: below it no stop has fired yet, so a
        # tiny realized DD is sample luck. Unfloored, DDC -> 0 made the score explode toward
        # -inf as DD -> 0 while DD == 0 exactly got the worst score (50).
        drawdown = max(max_relative_drawdown, DD_FLOOR)
        # adjusted drawdown function to account for how hard it is to compensate the loss
        # (-10% -> +11.11%, -50% -> +100%)
        DDC = (1.0 / (1.0 - drawdown) - 1.0)

        sharpe = calc_sharpe(results, min_date, max_date)

        # For candidates passing the drawdown guards above, penalize nonpositive
        # profit/Sharpe instead of multiplying two negatives into a favorable score.
        # The old formula multiplied profit by sharpe, so (negative profit) x (negative sharpe)
        # produced a negative ("good") loss and hyperopt could select money-losing parameter
        # sets. Score those by how bad they are instead.
        if profit_pc <= 0 or sharpe <= 0:
            return 1.0 + abs(profit_pc) * (1.0 + max_relative_drawdown) + abs(min(sharpe, 0))

        if profit_pc < 200:
            return -1.0*profit_pc/DDC*sharpe
        else:
            return 50
