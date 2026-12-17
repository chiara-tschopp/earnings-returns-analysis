"""
Look-ahead check for the pre-earnings volatility feature.

A feature that is known before earnings must not react when only the
earnings-day return changes. This script changes the earnings-day returns IN
MEMORY (the CSV files are only read, never written) and checks whether the
feature moves:

  old window: 30 days ending ON the earnings day        -> must fail
  new window: 30 days ending the day BEFORE earnings    -> must pass

It also prints how much of the original correlation came from the overlap.
Exit code is non-zero if the window used in the analysis leaks.
"""
import sys

import numpy as np
import pandas as pd

price = pd.read_csv('price_data.csv', parse_dates=['date'])
earn = pd.read_csv('earnings_dates.csv', parse_dates=['date'])

price = price.sort_values(['underlying', 'date']).reset_index(drop=True)
price['ret'] = price.groupby('underlying')['close_price'].transform(
    lambda x: np.log(x / x.shift(1)))
price = price.merge(earn[['underlying', 'date']].drop_duplicates().assign(e=True),
                    on=['underlying', 'date'], how='left')
is_earn = price['e'].eq(True)


def rolling_vol(ret: pd.Series, lag: int) -> pd.Series:
    return ret.groupby(price['underlying']).transform(
        lambda x: x.rolling(30, min_periods=15).std().shift(lag))


# one stock's earnings are ~60 trading days apart, so a 30-day window normally
# holds one event; bump one event per stock so that no earlier event interferes
one_event = price[is_earn].groupby('underlying').nth(20).index
bumped = price['ret'].copy()
bumped.loc[one_event] += 0.10

move = price.loc[is_earn, 'ret'].abs()
leaks = {}
print(f"{'window':<34}{'corr with |move|':>18}{'reacts to earnings day?':>26}")
for name, lag in [('ends ON earnings day (old)', 0),
                  ('ends day BEFORE earnings (new)', 1)]:
    before = rolling_vol(price['ret'], lag)
    after = rolling_vol(bumped, lag)
    leaks[lag] = not np.allclose(before[one_event], after[one_event])
    print(f"{name:<34}{before[is_earn].corr(move):>18.3f}"
          f"{'YES - leaks' if leaks[lag] else 'no':>26}")

assert leaks[0], 'the check itself is broken: it should flag the old window'
sys.exit(1 if leaks[1] else 0)
