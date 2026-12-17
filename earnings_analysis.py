"""
Earnings Day Return Analysis
Case Study - Stock Price Returns on Earnings Days

Returns computed as log returns throughout:
  r_t = ln(P_t / P_{t-1})
This gives time-additivity and better statistical properties,
which matters for cumulative drift and distributional analysis.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────────
C_BLUE   = '#2C5F8A'
C_RED    = '#C0392B'
C_GREEN  = '#27AE60'
C_ORANGE = '#E67E22'
C_GREY   = '#7F8C8D'

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
    'axes.grid': True, 'grid.alpha': 0.35, 'grid.linestyle': '--',
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.titlesize': 11, 'axes.labelsize': 9,
})

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
price = pd.read_csv('price_data.csv',     parse_dates=['date'])
idx   = pd.read_csv('index_data.csv',     parse_dates=['date'])
earn  = pd.read_csv('earnings_dates.csv', parse_dates=['date'])

# ══════════════════════════════════════════════════════════════════════════════
# 2. COMPUTE RETURNS
# ══════════════════════════════════════════════════════════════════════════════
# Daily log returns: r_t = ln(P_t / P_{t-1})
price = price.sort_values(['underlying', 'date'])
price['ret'] = price.groupby('underlying')['close_price'].transform(
    lambda x: np.log(x / x.shift(1))
)

# Index daily log returns — merge onto price
idx = idx.sort_values('date')
idx['idx_ret'] = np.log(idx['close_price'] / idx['close_price'].shift(1))
price = price.join(idx.set_index('date')['idx_ret'], on='date')

# Excess log return: additive by construction (no Jensen's inequality correction needed)
price['excess_ret'] = price['ret'] - price['idx_ret']

# Flag earnings days
earn_set = set(zip(earn['underlying'], earn['date']))
price['is_earnings'] = [(r.underlying, r.date) in earn_set for r in price.itertuples()]

# Split into earnings / non-earnings slices
edays = price[price['is_earnings']].copy()
ndays = price[~price['is_earnings'] & price['ret'].notna()].copy()

e_ret = edays['ret'].dropna()
n_ret = ndays['ret'].dropna()

# ══════════════════════════════════════════════════════════════════════════════
# 3. KEY STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
vol_ratio        = e_ret.std() / n_ret.std()
t_stat, p_val    = stats.ttest_ind(e_ret, n_ret)
sk_e, ku_e       = stats.skew(e_ret), stats.kurtosis(e_ret)
# Log return thresholds: ln(1.05) ≈ 4.88%,  ln(1.10) ≈ 9.53%
# Using these keeps the thresholds equivalent to ~5% and ~10% simple returns
pct_above_5      = (edays['ret'].abs() > np.log(1.05)).mean() * 100
pct_above_10     = (edays['ret'].abs() > np.log(1.10)).mean() * 100

# Beat/miss proxy: positive excess return = "beat"
edays['beat'] = edays['excess_ret'] > 0
beat_pct      = edays['beat'].mean() * 100

print("=" * 55)
print("EARNINGS DAY ANALYSIS — KEY STATISTICS")
print("=" * 55)
print(f"Earnings day  μ = {e_ret.mean()*100:.3f}%  σ = {e_ret.std()*100:.3f}%")
print(f"Non-earnings  μ = {n_ret.mean()*100:.3f}%  σ = {n_ret.std()*100:.3f}%")
print(f"Vol ratio (E/NE)   : {vol_ratio:.2f}×")
print(f"t-test p-value     : {p_val:.4f}")
print(f"Earnings skewness  : {sk_e:.3f}")
print(f"Earnings ex-kurt   : {ku_e:.3f}")
print(f"Moves > 5%         : {pct_above_5:.1f}% of events")
print(f"Moves > 10%        : {pct_above_10:.1f}% of events")
print(f"Beat rate (exc>0)  : {beat_pct:.1f}%")
print()

# ══════════════════════════════════════════════════════════════════════════════
# 4. PRE / POST EARNINGS DRIFT  (vectorized, ±10 trading days)
# ══════════════════════════════════════════════════════════════════════════════
WINDOW = 10

# Assign integer rank per stock so we can shift by lag
price['date_rank'] = price.groupby('underlying')['date'].rank(method='first').astype(int)

# Attach the earnings-day rank to each earnings event
earn_r = earn.merge(
    price[['underlying', 'date', 'date_rank']].rename(columns={'date_rank': 'earn_rank'}),
    on=['underlying', 'date'], how='inner'
)

# Cross-join each earnings event with all rows of the same stock, compute lag
merged = earn_r.merge(price[['underlying', 'date_rank', 'excess_ret']], on='underlying', how='inner')
merged['lag'] = merged['date_rank'] - merged['earn_rank']

# Average excess return at each lag offset
drift = merged[merged['lag'].between(-WINDOW, WINDOW)].groupby('lag')['excess_ret'].mean()

# ══════════════════════════════════════════════════════════════════════════════
# 5. VOLATILITY CLUSTERING
#    Does pre-earnings realized vol predict the magnitude of the earnings move?
# ══════════════════════════════════════════════════════════════════════════════
# shift(1): the window must END the day before earnings. Without it the
# earnings-day return is inside its own predictor (look-ahead).
price['rolling_vol'] = price.groupby('underlying')['ret'].transform(
    lambda x: x.rolling(30, min_periods=15).std().shift(1)
)
edays_v2 = edays.merge(
    price[['underlying', 'date', 'rolling_vol']], on=['underlying', 'date'], how='left'
)
valid_vol = edays_v2.dropna(subset=['rolling_vol', 'ret'])
corr_vol, p_vol = stats.pearsonr(valid_vol['rolling_vol'], valid_vol['ret'].abs())
print(f"Pre-earnings vol → |move| correlation : r = {corr_vol:.3f}  (p = {p_vol:.4f})")

# ══════════════════════════════════════════════════════════════════════════════
# 6. MOVE PERSISTENCE
#    Does a stock that moved a lot last quarter move a lot this quarter?
# ══════════════════════════════════════════════════════════════════════════════
edays_s = edays.sort_values(['underlying', 'date']).copy()
edays_s['prev_abs'] = edays_s.groupby('underlying')['ret'].transform(
    lambda x: x.abs().shift(1)
)
vp = edays_s.dropna(subset=['prev_abs', 'ret'])
corr_p, p_p = stats.pearsonr(vp['prev_abs'], vp['ret'].abs())
print(f"Earnings move persistence (|t| ~ |t-1|) : r = {corr_p:.3f}  (p = {p_p:.4f})")

# ══════════════════════════════════════════════════════════════════════════════
# 7. TEMPORAL BREAKDOWNS
# ══════════════════════════════════════════════════════════════════════════════
edays_s['year']    = edays_s['date'].dt.year
edays_s['quarter'] = edays_s['date'].dt.quarter
edays_s['dow']     = edays_s['date'].dt.dayofweek
ndays['year']      = ndays['date'].dt.year

quarterly = edays_s.groupby('quarter')['excess_ret'].agg(['mean', 'std', 'count'])
dow_stats = edays_s.groupby('dow')['excess_ret'].agg(['mean', 'std', 'count'])
yearly_ev = edays_s.groupby('year')['ret'].std() * 100
yearly_ne = ndays.groupby('year')['ret'].std() * 100

print("\nQuarterly mean excess returns:")
print((quarterly['mean'] * 100).round(4).to_string())
print("\nDay-of-week mean excess returns:")
dow_map = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri'}
print((dow_stats['mean'] * 100).rename(index=dow_map).round(4).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# 8. PER-STOCK STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
ss = edays_s.groupby('underlying').agg(
    mean_exc=('excess_ret', 'mean'),
    std_ret=('ret', 'std'),
    abs_move=('ret', lambda x: x.abs().mean())
).reset_index()
ns = ndays.groupby('underlying')['ret'].std().reset_index()
ns.columns = ['underlying', 'ne_std']
ss = ss.merge(ns, on='underlying')
ss['vol_ratio'] = ss['std_ret'] / ss['ne_std']

beat_by_stock = edays_s.groupby('underlying')['beat'].mean() * 100

print(f"\nPer-stock vol ratio — mean: {ss['vol_ratio'].mean():.2f}  "
      f"median: {ss['vol_ratio'].median():.2f}  max: {ss['vol_ratio'].max():.2f}")
print(f"Per-stock beat rate — mean: {beat_by_stock.mean():.1f}%  "
      f"min: {beat_by_stock.min():.1f}%  max: {beat_by_stock.max():.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Overview — Distribution & Summary Stats
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Earnings Day Log Return Analysis — Overview', fontsize=14, fontweight='bold', color='#2C3E50')

# 1A: Return distributions
ax = axes[0]
bins = np.linspace(-0.30, 0.30, 100)
ax.hist(n_ret.clip(-0.30, 0.30), bins=bins, density=True, alpha=0.5,
        color=C_GREY,  label=f'Non-Earnings (σ = {n_ret.std()*100:.2f}%)')
ax.hist(e_ret.clip(-0.30, 0.30), bins=bins, density=True, alpha=0.65,
        color=C_BLUE, label=f'Earnings Day (σ = {e_ret.std()*100:.2f}%)')
ax.axvline(0,              color='black',    lw=1,   ls='--', alpha=0.5)
ax.axvline(e_ret.mean(),   color=C_ORANGE,   lw=2,   ls='--',
           label=f'Earnings μ = {e_ret.mean()*100:.2f}%')
ax.set_title(f'Log Return Distribution: Earnings vs Non-Earnings\n'
             f'Vol ratio: {vol_ratio:.2f}× | Skew: {sk_e:.2f} | Ex-Kurt: {ku_e:.2f}')
ax.set_xlabel('Daily Log Return')
ax.set_ylabel('Density')
ax.legend(fontsize=8)
ax.set_xlim(-0.32, 0.32)

# 1B: Absolute move distribution
ax = axes[1]
ax.hist(edays['ret'].abs() * 100, bins=60, color=C_ORANGE, alpha=0.8, edgecolor='white')
ax.axvline(5,  color=C_RED,     lw=1.5, ls='--', label=f'> 5% : {pct_above_5:.1f}% of events')
ax.axvline(10, color='darkred', lw=1.5, ls='--', label=f'> 10%: {pct_above_10:.1f}% of events')
ax.set_title('Distribution of Absolute Move Size on Earnings Days\n(log return, thresholds ≈ 5% / 10% simple return)')
ax.set_xlabel('|Log Return| (%)')
ax.set_ylabel('# Events')
ax.legend(fontsize=8)
ax.set_xlim(0, 45)

plt.tight_layout()
plt.savefig('fig1_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("\nFig 1 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Stock-Level Deep Dive
# ══════════════════════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))
fig2.suptitle('Stock-Level Patterns on Earnings Days (Log Returns)', fontsize=14, fontweight='bold', color='#2C3E50')

# 2A: Per-stock mean excess return distribution
ax = axes[0, 0]
ax.hist(ss['mean_exc'] * 100, bins=30, color=C_BLUE, alpha=0.8, edgecolor='white')
ax.axvline(0, color='black', lw=1.5, ls='--')
ax.axvline(ss['mean_exc'].mean() * 100, color=C_RED, lw=2, ls='--',
           label=f'Cross-stock mean: {ss["mean_exc"].mean()*100:.2f}%')
ax.set_title('Distribution of Per-Stock Mean Excess Log Return\n(all earnings events per stock)')
ax.set_xlabel('Mean Excess Log Return (%)'); ax.set_ylabel('# Stocks')
ax.legend(fontsize=8)

# 2B: Vol ratio vs mean excess return scatter
ax = axes[0, 1]
sc = ax.scatter(ss['vol_ratio'], ss['mean_exc'] * 100,
                c=ss['abs_move'] * 100, cmap='RdYlGn_r', s=80, alpha=0.8, edgecolors='white')
plt.colorbar(sc, ax=ax, label='Avg |Return| on Earnings Day (%)')
ax.axhline(0, color='black', lw=1, ls='--', alpha=0.5)
ax.set_title('Per-Stock: Vol Ratio vs Mean Excess Log Return\n(color = avg absolute log move)')
ax.set_xlabel('Vol Ratio (Earnings / Non-Earnings)')
ax.set_ylabel('Mean Excess Log Return (%)')

# 2C: Heatmap — top 20 most volatile stocks, first 20 events
ax = axes[1, 0]
top20 = ss.nlargest(20, 'abs_move')['underlying']
heat_data = earn.merge(
    edays_s[['underlying', 'date', 'excess_ret']], on=['underlying', 'date'], how='inner'
)
heat_data = heat_data[heat_data['underlying'].isin(top20)]
heat_data['event_num'] = heat_data.groupby('underlying').cumcount()
heat_pivot = heat_data[heat_data['event_num'] < 20].pivot_table(
    index='underlying', columns='event_num', values='excess_ret'
)
sns.heatmap(heat_pivot * 100, ax=ax, cmap='RdYlGn', center=0, vmin=-20, vmax=20,
            cbar_kws={'label': 'Excess Return (%)'}, linewidths=0.3,
            xticklabels=False)
ax.set_title('Top 20 Most Volatile Stocks:\nExcess Log Return per Earnings Event (first 20 events)')
ax.set_xlabel('Earnings Event #'); ax.set_ylabel('Stock')

# 2D: Per-stock beat rate distribution
ax = axes[1, 1]
ax.hist(beat_by_stock.values, bins=25, color=C_GREEN, alpha=0.8, edgecolor='white')
ax.axvline(50, color='black', lw=1.5, ls='--', label='50% baseline')
ax.axvline(beat_by_stock.mean(), color=C_RED, lw=2, ls='--',
           label=f'Mean: {beat_by_stock.mean():.1f}%')
ax.set_title('Per-Stock Beat Rate Distribution\n(% events with positive excess log return)')
ax.set_xlabel('Beat Rate (%)'); ax.set_ylabel('# Stocks')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('fig2_stock_level.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Fig 2 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Volatility Clustering & Persistence
# ══════════════════════════════════════════════════════════════════════════════
fig3, axes = plt.subplots(2, 2, figsize=(16, 12))
fig3.suptitle('Volatility Clustering & Move Persistence (Log Returns)', fontsize=14, fontweight='bold', color='#2C3E50')

# 3A: Pre-earnings rolling vol → earnings move size
ax = axes[0, 0]
ax.scatter(valid_vol['rolling_vol'] * 100, valid_vol['ret'].abs() * 100,
           alpha=0.15, s=15, color=C_BLUE, edgecolors='none')
m, b = np.polyfit(valid_vol['rolling_vol'] * 100, valid_vol['ret'].abs() * 100, 1)
xl = np.linspace(valid_vol['rolling_vol'].min() * 100, valid_vol['rolling_vol'].max() * 100, 100)
ax.plot(xl, m * xl + b, color=C_RED, lw=2, label=f'r = {corr_vol:.2f}  (p = {p_vol:.4f})')
ax.set_title('Pre-Earnings 30-Day Rolling Log Vol → Earnings Move Size')
ax.set_xlabel('30-Day Rolling Log Vol (%) before earnings')
ax.set_ylabel('|Earnings Day Log Return| (%)')
ax.legend(fontsize=8)

# 3B: Move persistence across earnings events
ax = axes[0, 1]
ax.scatter(vp['prev_abs'] * 100, vp['ret'].abs() * 100,
           alpha=0.15, s=15, color=C_ORANGE, edgecolors='none')
m2, b2 = np.polyfit(vp['prev_abs'] * 100, vp['ret'].abs() * 100, 1)
xl2 = np.linspace(0, vp['prev_abs'].max() * 100, 100)
ax.plot(xl2, m2 * xl2 + b2, color=C_RED, lw=2,
        label=f'r = {corr_p:.2f}  (p = {p_p:.4f})')
ax.set_title('Earnings Move Persistence\n|Log Return(t)| vs |Log Return(t-1)| — same stock')
ax.set_xlabel('|Previous Earnings Log Return| (%)')
ax.set_ylabel('|Current Earnings Log Return| (%)')
ax.legend(fontsize=8)
ax.set_xlim(0, 40); ax.set_ylim(0, 40)

# 3C: Quantile comparison
ax = axes[1, 0]
quantiles = np.linspace(0.01, 0.99, 99)
e_q = np.quantile(e_ret, quantiles)
n_q = np.quantile(n_ret, quantiles)
ax.plot(quantiles * 100, e_q * 100, color=C_BLUE, lw=2, label='Earnings days')
ax.plot(quantiles * 100, n_q * 100, color=C_GREY, lw=2, ls='--', label='Non-earnings')
ax.axhline(0, color='black', lw=0.8, alpha=0.5)
ax.fill_between(quantiles * 100, e_q * 100, n_q * 100, alpha=0.15, color=C_BLUE)
ax.set_title('Quantile Comparison:\nEarnings vs Non-Earnings Log Returns')
ax.set_xlabel('Percentile'); ax.set_ylabel('Log Return (%)')
ax.legend(fontsize=8)

# 3D: Per-stock earnings vol ratio histogram
ax = axes[1, 1]
ax.hist(ss['vol_ratio'], bins=30, color=C_BLUE, alpha=0.8, edgecolor='white')
ax.axvline(ss['vol_ratio'].mean(), color=C_RED, lw=2, ls='--',
           label=f'Mean = {ss["vol_ratio"].mean():.2f}×')
ax.set_title('Per-Stock Earnings Log-Vol Ratio\n(Earnings σ / Non-Earnings σ of log returns)')
ax.set_xlabel('Volatility Ratio'); ax.set_ylabel('# Stocks')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('fig3_volatility.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Fig 3 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Drift & Temporal Patterns
# ══════════════════════════════════════════════════════════════════════════════
fig4, axes = plt.subplots(2, 2, figsize=(16, 12))
fig4.suptitle('Temporal & Drift Patterns Around Earnings (Log Returns)', fontsize=14, fontweight='bold', color='#2C3E50')

# 4A: Pre/post earnings drift
ax = axes[0, 0]
lags = drift.index.tolist()
vals = drift.values * 100
bar_c = [C_GREEN if l < 0 else (C_ORANGE if l == 0 else C_BLUE) for l in lags]
ax.bar(lags, vals, color=bar_c, alpha=0.8, edgecolor='white', lw=0.5)
ax.axhline(0, color='black', lw=1)
ax.legend(handles=[
    Patch(facecolor=C_GREEN,  label='Pre-earnings'),
    Patch(facecolor=C_ORANGE, label='Earnings day (lag=0)'),
    Patch(facecolor=C_BLUE,   label='Post-earnings')
], fontsize=8)
ax.set_title('Average Excess Log Return ±10 Trading Days Around Earnings')
ax.set_xlabel('Trading Days Relative to Earnings')
ax.set_ylabel('Mean Excess Log Return (%)')
ax_t = ax.twinx()
ax_t.plot(lags, np.cumsum(vals), color='purple', lw=2, alpha=0.6, label='Cumulative')
ax_t.set_ylabel('Cumulative Excess Log Ret (%)', color='purple', fontsize=8)
ax_t.tick_params(axis='y', labelcolor='purple')

# 4B: Quarterly pattern
ax = axes[0, 1]
q_labels = ['Q1', 'Q2', 'Q3', 'Q4']
q_means  = quarterly['mean'].values * 100
q_errs   = (quarterly['std'] / np.sqrt(quarterly['count'])).values * 100 * 1.96
bar_c = [C_GREEN if v >= 0 else C_RED for v in q_means]
ax.bar(q_labels, q_means, color=bar_c, alpha=0.8, edgecolor='white')
ax.errorbar(q_labels, q_means, yerr=q_errs, fmt='none', color='black', capsize=4, lw=1.5)
ax.axhline(0, color='black', lw=1)
ax.set_title('Mean Excess Log Return by Quarter')
ax.set_ylabel('Mean Excess Log Return (%)')
for i, (v, n) in enumerate(zip(q_means, quarterly['count'])):
    ax.text(i, v + (0.08 if v >= 0 else -0.2), f'n={int(n)}', ha='center', fontsize=8)

# 4C: Day of week pattern
ax = axes[1, 0]
dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
dm = [dow_stats['mean'].get(i, 0) * 100 for i in range(5)]
dc = [int(dow_stats['count'].get(i, 0)) for i in range(5)]
de = [dow_stats['std'].get(i, 0) / max(np.sqrt(c), 1) * 1.96 * 100 for i, c in enumerate(dc)]
bar_c2 = [C_GREEN if v >= 0 else C_RED for v in dm]
ax.bar(dow_labels, dm, color=bar_c2, alpha=0.8, edgecolor='white')
ax.errorbar(dow_labels, dm, yerr=de, fmt='none', color='black', capsize=4, lw=1.5)
for i, c in enumerate(dc):
    ax.text(i, min(dm) - 0.3, f'n={c}', ha='center', fontsize=7, color=C_GREY)
ax.axhline(0, color='black', lw=1)
ax.set_title('Mean Excess Log Return by Day of Week (Earnings Days)')
ax.set_ylabel('Mean Excess Log Return (%)')

# 4D: Yearly volatility trend
ax = axes[1, 1]
ax.plot(yearly_ev.index, yearly_ev.values, 'o-', color=C_BLUE,  lw=2, ms=5, label='Earnings days σ')
ax.plot(yearly_ne.index, yearly_ne.values, 's--', color=C_GREY, lw=1.5, ms=4, label='Non-earnings σ')
ax.set_title('Earnings vs Non-Earnings Log-Return Volatility by Year')
ax.set_xlabel('Year'); ax.set_ylabel('Std Dev of Log Returns (%)')
ax.legend(fontsize=8)
ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('fig4_drift_temporal.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Fig 4 saved.')

print('Done. All figures saved.')
