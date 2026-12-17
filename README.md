# Earnings Day Stock Return Analysis

Case study on how 100 anonymised and altered US stocks move on earnings days, over 10 years (4,000 earnings events). It combines standard statistics with topological data analysis (TDA).

**Main result:** in this dataset, earnings days are 2.7× as volatile as normal days, but nothing tested here predicts the size of the move. An earlier version of this README claimed otherwise. That claim came from a look-ahead error, described below.

## Key findings

| Finding | Result |
|---------|--------|
| Earnings-day volatility vs normal days | **2.71×** |
| Events with a move larger than 5% | **42.2%** |
| Pre-earnings volatility → move size | r = **0.11**, below the shuffled null (0.16) |
| Previous earnings move → next move size | r = **0.12** (shuffled null: 0.05) |
| Predicting move size, 5-fold CV R² | **0.009** |
| Same, with TDA path-shape features | **0.009** (no improvement) |
| Walk-forward R², 2019–2025 | 0.011 without TDA, 0.003 with TDA |
| Mean excess return on earnings days | −1.36% (supplied data appears altered, see below) |

## Correction: look-ahead in the first version

The first version reported that path-shape features raised R² from 0.33 to 0.40. This was wrong, for two reasons:

1. **The volatility window included the earnings day.** The "pre-earnings" 30-day volatility ended *on* the earnings day, so the move being predicted was inside its own predictor.
2. **One feature used future data.** The stock-level volatility ratio was computed over the full sample, including later earnings moves.

| 5-fold CV R² (`tda_analysis.py`) | Without TDA | With TDA |
|---|---|---|
| Original code | 0.236 | 0.288 |
| Volatility window fixed | 0.033 | 0.033 |
| Both fixed (current code) | **0.009** | **0.009** |

The original code gives 0.236 → 0.288 when rerun. The published 0.33 → 0.40 could not be reproduced from it.

**Why TDA seemed to help:** the leaky volatility mixed normal volatility with the earnings move. The TDA features are a rough proxy for normal volatility, so they helped the regression separate the two. With a clean volatility feature they add nothing.

The same error had inflated the correlation between volatility and move size from 0.11 to 0.45.

`leakage_check.py` now tests for this: it changes only the earnings-day return, in memory, and fails if the feature reacts.

## The supplied data appears to have been altered

The data files came with the case study and are used **exactly as provided**. Nothing in them was changed for this analysis. However, the earnings-day prices appear to have been altered before they were supplied:

- One anonymised series could be matched to a listed stock. On the ordinary days checked, its returns agree with public prices. On the earnings days checked, they do not: one day shows −13.5% in the file against −2.7% in the market.
- All 100 stocks have a negative average excess return on earnings days, which would be very unusual in real market data.

Only one series was compared with public prices, so this is strong evidence rather than proof for the other 99. The case study does not mention any alteration, and the reason for it is not known.

**What this means for the results:** the 2.71× volatility ratio, the share of moves above 5% and the −1.36% average describe this dataset. They are not evidence about real markets, or that markets over-price earnings expectations.

## Method

- **Returns:** log returns, `ln(Pₜ/Pₜ₋₁)`
- **Excess return:** stock return minus the return of the supplied benchmark index
- **Drift:** ±10 trading days around each earnings date
- **Null model:** returns shuffled within each stock, which keeps each stock's distribution and destroys timing
- **Prediction:** Ridge regression on features known the day before earnings, scored by 5-fold CV and by yearly walk-forward
- **TDA, persistent homology:** delay embedding of the 10 daily returns before earnings, summarised by H0 and H1 persistence
- **TDA, Mapper:** PCA lens with DBSCAN clustering, exploratory only

## What the checks show

**Shuffled null (`robustness_return_shuffle.py`)**

| Metric | Real | Shuffled |
|---|---|---|
| Volatility ratio | 2.71× | 0.99× |
| Earnings-day mean excess return | −1.36% | −0.01% |
| Volatility → move size (r) | 0.107 | 0.159 |
| Previous move → move size (r) | 0.119 | 0.048 |

The volatility spike is tied to the earnings dates. Pre-earnings volatility does no better than the null, so the link is only that volatile stocks move more in general. The shuffle cannot detect look-ahead or altered source data.

**Subgroups since 2020 (`tda_subgroup_analysis.py`)**

Mapper gives 125 nodes for low movers and 114 for high movers. The groups are defined by the outcome itself and the difference has not been tested for significance, so this is descriptive only.

## Figures

### Earnings days vs normal days

![Return distributions on earnings and non-earnings days](fig1_overview.png)

Earnings-day returns are far more spread out than normal days (2.71× the volatility), and 42% of moves are larger than 5%.

### Nothing tested predicts the size of the move

![Path-shape features and prediction test](fig7_tda_predictive.png)

Bottom right: R² is 0.009 with and without the TDA features, and the error bars include zero.

### Real returns vs shuffled returns

![Real data compared with the shuffled null model](fig5_shuffled_robustness.png)

The volatility spike disappears when returns are shuffled. Bottom right: pre-earnings volatility has a weaker link to move size in the real data (0.107) than in the shuffled data (0.159).

### Volatility and previous moves

![Volatility, persistence and quantile comparison](fig3_volatility.png)

Pre-earnings volatility (r = 0.11) and the previous earnings move (r = 0.12) are only weakly related to the next move.

<details>
<summary>More figures: stock level, drift, Mapper, persistent homology, subgroups</summary>

**Differences between stocks**

![Stock-level patterns](fig2_stock_level.png)

All 100 stocks have a negative average, one of the signs that the supplied data was altered.

**Drift and timing**

![Drift around earnings, by quarter, weekday and year](fig4_drift_temporal.png)

The negative average is confined to the earnings day and appears in every quarter and on every weekday.

**Drift vs permuted days**

![Drift compared with a lag-permutation null](fig_drift_vs_null.png)

Made by an earlier script that is not in this repository, so the current code does not regenerate it.

**Mapper graph**

![Mapper graph of earnings events](fig5_mapper.png)

Exploratory only. Each node is a group of similar events, coloured by average move size.

**Persistent homology**

![Persistence barcodes and diagrams](fig6_persistence.png)

The "significant" counts in the titles should not be read as real clusters. The cutoff is the median lifetime, so about half of the points always pass it.

**Subgroups since 2020**

![Topology of high and low movers](fig_tda_subgroups.png)

Descriptive only: the groups are defined by the outcome, and the differences were not tested.

</details>

## Files

| File | Purpose |
|------|---------|
| `earnings_analysis.py` | Core statistics, figures 1–4 |
| `robustness_return_shuffle.py` | Shuffled null model |
| `tda_analysis.py` | Mapper, persistent homology, prediction test |
| `tda_subgroup_analysis.py` | Subgroups since 2020 |
| `leakage_check.py` | Look-ahead test for the volatility feature |

## Running it

The data files are not included. Place these in the repository root:

- `price_data.csv`: `underlying`, `date`, `close_price`
- `index_data.csv`: `underlying`, `date`, `close_price`
- `earnings_dates.csv`: `underlying`, `date`

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn networkx ripser persim kmapper
python leakage_check.py
python earnings_analysis.py
python robustness_return_shuffle.py
python tda_analysis.py
python tda_subgroup_analysis.py
```

The scripts only read the data files and never write to them.

## Limits and next steps

- One dataset with about 40 events per stock
- No option prices: the useful benchmark is whether any forecast beats the option-implied move
- The volatility result should be repeated on public prices with verified announcement times
