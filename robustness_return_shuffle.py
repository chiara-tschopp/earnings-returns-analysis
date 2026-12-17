"""
Robustness Check: Return Shuffling Null Model
=============================================
Shuffles log RETURNS within each stock (not prices).

WHY return shuffling is the correct null model:
  - Preserves the exact marginal return distribution
    (same mean, std, skewness, kurtosis per stock)
  - Destroys all temporal structure (autocorrelation,
    event-clustering, momentum, mean-reversion)
  - Earnings dates stay fixed; only the returns assigned
    to those dates are randomised
  - Any signal that survives shuffling is a cross-sectional
    artifact (e.g. high-vol stocks have high vol on all days),
    NOT a genuine temporal/event-driven pattern
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Style ─────────────────────────────────────────────────────────────────────
C_BLUE   = '#2C5F8A'
C_GREY   = '#7F8C8D'
C_ORANGE = '#E67E22'
C_SHUF   = '#AAB7B8'

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
    'axes.grid': True, 'grid.alpha': 0.35, 'grid.linestyle': '--',
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.titlesize': 11, 'axes.labelsize': 9,
})

# ── 1. Load ───────────────────────────────────────────────────────────────────
price = pd.read_csv('price_data.csv',    parse_dates=['date'])
idx   = pd.read_csv('index_data.csv',    parse_dates=['date'])
earn  = pd.read_csv('earnings_dates.csv', parse_dates=['date'])

# ── 2. Real log returns ───────────────────────────────────────────────────────
price = price.sort_values(['underlying', 'date'])
price['ret'] = price.groupby('underlying')['close_price'].transform(
    lambda x: np.log(x / x.shift(1)))

idx = idx.sort_values('date')
idx['idx_ret'] = np.log(idx['close_price'] / idx['close_price'].shift(1))

price = price.join(idx.set_index('date')['idx_ret'], on='date')
price['excess_ret'] = price['ret'] - price['idx_ret']

earn_set = set(zip(earn['underlying'], earn['date']))
price['is_earnings'] = [(r.underlying, r.date) in earn_set
                        for r in price.itertuples()]

# date rank for drift window
price['date_rank'] = (price.groupby('underlying')['date']
                           .rank(method='first').astype(int))

# ── 3. Real-data metrics ──────────────────────────────────────────────────────
edays = price[price['is_earnings']].copy()
ndays = price[~price['is_earnings'] & price['ret'].notna()].copy()
e_ret = edays['ret'].dropna()
n_ret = ndays['ret'].dropna()
vol_ratio = e_ret.std() / n_ret.std()

# Drift window
WINDOW = 10
earn_r = earn.merge(
    price[['underlying', 'date', 'date_rank']].rename(
        columns={'date_rank': 'earn_rank'}),
    on=['underlying', 'date'], how='inner')
merged = earn_r.merge(
    price[['underlying', 'date_rank', 'excess_ret']], on='underlying', how='inner')
merged['lag'] = merged['date_rank'] - merged['earn_rank']
drift = merged[merged['lag'].between(-WINDOW, WINDOW)].groupby('lag')['excess_ret'].mean()

# Rolling vol -> |move|
# shift(1): the window must END the day before earnings. Without it the
# earnings-day return is inside its own predictor (look-ahead).
price['rolling_vol'] = price.groupby('underlying')['ret'].transform(
    lambda x: x.rolling(30, min_periods=15).std().shift(1))
edays_v = edays.merge(price[['underlying', 'date', 'rolling_vol']],
                      on=['underlying', 'date'], how='left')
valid_vol = edays_v.dropna(subset=['rolling_vol', 'ret'])
corr_vol, p_vol = stats.pearsonr(valid_vol['rolling_vol'], valid_vol['ret'].abs())

# Move persistence (prev earnings |move| -> current |move|)
edays_s = edays.sort_values(['underlying', 'date']).copy()
edays_s['prev_abs'] = edays_s.groupby('underlying')['ret'].transform(
    lambda x: x.abs().shift(1))
vp = edays_s.dropna(subset=['prev_abs', 'ret'])
corr_p, p_p = stats.pearsonr(vp['prev_abs'], vp['ret'].abs())

# ── 4. Shuffled-return null model ─────────────────────────────────────────────
np.random.seed(42)

price_shuf = price[['underlying', 'date', 'ret', 'idx_ret',
                     'date_rank', 'is_earnings']].copy()

# KEY STEP: shuffle log returns within each stock.
# Dates are unchanged; only the returns are re-assigned randomly.
price_shuf['ret'] = price_shuf.groupby('underlying')['ret'].transform(
    lambda x: x.sample(frac=1, random_state=42).values)

# Excess return: shuffled stock ret, but REAL index ret
price_shuf['excess_ret'] = price_shuf['ret'] - price_shuf['idx_ret']

# --- shuffled vol ratio ---
edays_shuf = price_shuf[price_shuf['is_earnings']].copy()
ndays_shuf = price_shuf[~price_shuf['is_earnings'] & price_shuf['ret'].notna()].copy()
e_ret_shuf = edays_shuf['ret'].dropna()
n_ret_shuf = ndays_shuf['ret'].dropna()
vol_ratio_shuf = e_ret_shuf.std() / n_ret_shuf.std()

# --- shuffled drift ---
earn_r_shuf = earn.merge(
    price_shuf[['underlying', 'date', 'date_rank']].rename(
        columns={'date_rank': 'earn_rank'}),
    on=['underlying', 'date'], how='inner')
merged_shuf = earn_r_shuf.merge(
    price_shuf[['underlying', 'date_rank', 'excess_ret']], on='underlying', how='inner')
merged_shuf['lag'] = merged_shuf['date_rank'] - merged_shuf['earn_rank']
drift_shuf = (merged_shuf[merged_shuf['lag'].between(-WINDOW, WINDOW)]
              .groupby('lag')['excess_ret'].mean())

# --- shuffled rolling vol correlation ---
price_shuf['rolling_vol'] = price_shuf.groupby('underlying')['ret'].transform(
    lambda x: x.rolling(30, min_periods=15).std().shift(1))
edays_v_shuf = edays_shuf.merge(
    price_shuf[['underlying', 'date', 'rolling_vol']],
    on=['underlying', 'date'], how='left')
valid_vol_shuf = edays_v_shuf.dropna(subset=['rolling_vol', 'ret'])
corr_vol_shuf, p_vol_shuf = stats.pearsonr(
    valid_vol_shuf['rolling_vol'], valid_vol_shuf['ret'].abs())

# --- shuffled persistence ---
edays_shuf_s = edays_shuf.sort_values(['underlying', 'date']).copy()
edays_shuf_s['prev_abs'] = edays_shuf_s.groupby('underlying')['ret'].transform(
    lambda x: x.abs().shift(1))
vp_shuf = edays_shuf_s.dropna(subset=['prev_abs', 'ret'])
corr_p_shuf, p_p_shuf = stats.pearsonr(vp_shuf['prev_abs'], vp_shuf['ret'].abs())

# ── 5. Print results ──────────────────────────────────────────────────────────
print("=" * 62)
print("RETURN-SHUFFLED ROBUSTNESS CHECK")
print("=" * 62)
print(f"{'Metric':<38} {'Real':>10} {'Shuffled':>10}")
print("-" * 62)
print(f"{'Vol ratio (earnings / non-earnings)':<38} {vol_ratio:>10.3f}x {vol_ratio_shuf:>9.3f}x")
print(f"{'Earnings day σ (%)':<38} {e_ret.std()*100:>10.3f} {e_ret_shuf.std()*100:>10.3f}")
print(f"{'Non-earnings σ (%)':<38} {n_ret.std()*100:>10.3f} {n_ret_shuf.std()*100:>10.3f}")
print(f"{'Rolling vol -> |move| r':<38} {corr_vol:>10.3f} {corr_vol_shuf:>10.3f}")
print(f"{'  p-value':<38} {p_vol:>10.4f} {p_vol_shuf:>10.4f}")
print(f"{'Move persistence r':<38} {corr_p:>10.3f} {corr_p_shuf:>10.3f}")
print(f"{'  p-value':<38} {p_p:>10.4f} {p_p_shuf:>10.4f}")
print(f"{'Drift at lag=0 (%)':<38} {drift.loc[0]*100:>10.4f} {drift_shuf.loc[0]*100:>10.4f}")
print(f"{'Max |drift| across ±10d window (%)':<38} {drift.abs().max()*100:>10.4f} {drift_shuf.abs().max()*100:>10.4f}")
print()
print("Distribution check — margins preserved (should match):")
print(f"{'Skewness   real vs shuf':<38} {stats.skew(e_ret):>10.3f} {stats.skew(e_ret_shuf):>10.3f}")
print(f"{'Ex-kurtosis real vs shuf':<38} {stats.kurtosis(e_ret):>10.3f} {stats.kurtosis(e_ret_shuf):>10.3f}")

# ── 6. Figure ─────────────────────────────────────────────────────────────────
fig5, axes = plt.subplots(2, 2, figsize=(16, 12))
fig5.suptitle(
    'Robustness Check: Real Returns vs Return-Shuffled Null Model\n'
    'Returns shuffled within each stock — preserves distribution, destroys temporal structure',
    fontsize=13, fontweight='bold', color='#2C3E50')

# 6A: Vol ratio bar
ax = axes[0, 0]
bars = ax.bar(['Real\nreturns', 'Shuffled\nreturns'],
              [vol_ratio, vol_ratio_shuf],
              color=[C_BLUE, C_SHUF], alpha=0.85, edgecolor='white', width=0.42)
ax.axhline(1.0, color='black', lw=1.5, ls='--', label='Ratio = 1.0 (null)')
for bar, val in zip(bars, [vol_ratio, vol_ratio_shuf]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.04,
            f'{val:.2f}×', ha='center', fontsize=13, fontweight='bold')
ax.set_title(f'Vol Ratio (Earnings σ / Non-Earnings σ)\nReal: {vol_ratio:.2f}×  →  Shuffled: {vol_ratio_shuf:.2f}×  [collapses to null]')
ax.set_ylabel('Volatility Ratio')
ax.set_ylim(0, vol_ratio * 1.35)
ax.legend(fontsize=9)

# 6B: Drift
ax = axes[0, 1]
lags = drift.index.tolist()
ax.bar([l - 0.2 for l in lags], drift.values * 100,
       width=0.38, color=C_BLUE, alpha=0.8, label='Real returns', edgecolor='white')
ax.bar([l + 0.2 for l in lags], drift_shuf.values * 100,
       width=0.38, color=C_SHUF, alpha=0.8, label='Shuffled returns', edgecolor='white')
ax.axhline(0, color='black', lw=1)
ax.axvline(0, color=C_ORANGE, lw=1.5, ls='--', alpha=0.7, label='Earnings day')
ax.set_title('Pre/Post Earnings Drift: Real vs Shuffled\nDrift structure completely disappears under shuffling')
ax.set_xlabel('Trading Days Relative to Earnings')
ax.set_ylabel('Mean Excess Log Return (%)')
ax.legend(fontsize=8)

# 6C: Rolling vol scatter with fits
ax = axes[1, 0]
ax.scatter(valid_vol['rolling_vol'] * 100, valid_vol['ret'].abs() * 100,
           alpha=0.08, s=10, color=C_BLUE, edgecolors='none', label='Real')
ax.scatter(valid_vol_shuf['rolling_vol'] * 100, valid_vol_shuf['ret'].abs() * 100,
           alpha=0.08, s=10, color=C_SHUF, edgecolors='none', label='Shuffled')
x_r = np.linspace(valid_vol['rolling_vol'].min() * 100,
                  valid_vol['rolling_vol'].max() * 100, 100)
mr, br = np.polyfit(valid_vol['rolling_vol'] * 100, valid_vol['ret'].abs() * 100, 1)
ax.plot(x_r, mr * x_r + br, color=C_BLUE, lw=2.5,
        label=f'Real: r = {corr_vol:.3f}')
x_s = np.linspace(valid_vol_shuf['rolling_vol'].min() * 100,
                  valid_vol_shuf['rolling_vol'].max() * 100, 100)
ms, bs = np.polyfit(valid_vol_shuf['rolling_vol'] * 100,
                    valid_vol_shuf['ret'].abs() * 100, 1)
ax.plot(x_s, ms * x_s + bs, color=C_GREY, lw=2.5,
        label=f'Shuffled: r = {corr_vol_shuf:.3f}')
ax.set_title('Rolling Vol → |Earnings Move|: Real vs Shuffled\n'
             f'Residual r={corr_vol_shuf:.3f} = cross-stock variance effect (not temporal)')
ax.set_xlabel('30-Day Rolling Vol (%) before earnings')
ax.set_ylabel('|Earnings Day Log Return| (%)')
ax.legend(fontsize=8)

# 6D: Summary bar
ax = axes[1, 1]
metrics   = ['Rolling Vol\n→ |Move|', 'Move\nPersistence']
real_vals = [corr_vol,      corr_p]
shuf_vals = [corr_vol_shuf, corr_p_shuf]
x = np.arange(len(metrics))
w = 0.32
bars_r = ax.bar(x - w / 2, real_vals, width=w, color=C_BLUE, alpha=0.85,
                label='Real returns', edgecolor='white')
bars_s = ax.bar(x + w / 2, shuf_vals, width=w, color=C_SHUF, alpha=0.85,
                label='Shuffled (null)', edgecolor='white')
for bar, val in zip(list(bars_r) + list(bars_s), real_vals + shuf_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.004,
            f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
ax.axhline(0, color='black', lw=1)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10)
ax.set_ylabel('Pearson r with |Earnings Move|')
ax.set_title('Signal Decomposition: Total vs Cross-Sectional Artifact\n'
             'Shuffled = cross-stock σ effect only; only a positive gap would be temporal signal')
ax.legend(fontsize=9)
# annotate genuine signal
for i, (rv, sv) in enumerate(zip(real_vals, shuf_vals)):
    gap = rv - sv
    mid = (rv + sv) / 2
    ax.annotate(f'Real − shuffled:\n{gap:+.3f}',
                xy=(i, mid), xytext=(i + 0.5, mid),
                fontsize=8, color=C_ORANGE, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.5))
ax.set_ylim(-0.02, max(real_vals) * 1.55)

plt.tight_layout()
plt.savefig('fig5_shuffled_robustness.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print('\nFig saved: fig5_shuffled_robustness.png')
