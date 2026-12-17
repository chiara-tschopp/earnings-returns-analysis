"""
TDA Subgroup Analysis — Post-2020 Earnings
==========================================
Filters to post-2020 earnings events and splits stocks into:
  a) High Movers vs Low Movers  (by median mean |excess return| per stock)
  b) Avg Positive vs Avg Negative  (by sign of mean excess return per stock)

For each subgroup, runs:
  1. Persistent Homology (Ripser) on the full feature matrix
     Features: rolling_vol, prev_abs, stock_vol_ratio, q_sin, q_cos, year_norm
  2. Takens Delay Embedding on per-stock earnings return sequences
  3. Mapper graph (KeplerMapper + PCA lens)

Output: fig_tda_subgroups.png

Dependencies:
  pip install ripser kmapper scikit-learn pandas numpy matplotlib --break-system-packages
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # swap for %matplotlib inline in Jupyter
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from ripser import ripser
import kmapper as km
import warnings
warnings.filterwarnings('ignore')

# ── Colour palette ─────────────────────────────────────────────────────────────
NAVY   = '#1E2761'
ICE    = '#CADCFC'
ACCENT = '#E67E22'
PURPLE = '#6C3483'
C_HIGH = '#C0392B'   # red  — high movers
C_LOW  = '#2980B9'   # blue — low movers
C_POS  = '#27AE60'   # green — avg positive
C_NEG  = '#8E44AD'   # purple — avg negative

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
    'axes.grid': True, 'grid.alpha': 0.30,
    'font.size': 9, 'axes.titlesize': 10,
})

np.random.seed(42)

# ── 1. Load data ───────────────────────────────────────────────────────────────
price = pd.read_csv('price_data.csv',    parse_dates=['date'])
earn  = pd.read_csv('earnings_dates.csv', parse_dates=['date'])
idx   = pd.read_csv('index_data.csv',    parse_dates=['date'])

# ── 2. Compute log returns & excess returns ────────────────────────────────────
price = price.sort_values(['underlying', 'date'])
price['ret'] = price.groupby('underlying')['close_price'].transform(
    lambda x: np.log(x / x.shift(1)))

idx = idx.sort_values('date')
idx['idx_ret'] = np.log(idx['close_price'] / idx['close_price'].shift(1))

price = price.join(idx.set_index('date')['idx_ret'], on='date')
price['excess_ret'] = price['ret'] - price['idx_ret']

# ── 3. Rolling vol (computed BEFORE filtering to earnings days) ────────────────
# shift(1): the window must END the day before earnings. Without it the
# earnings-day return is inside its own predictor (look-ahead).
price['rolling_vol'] = price.groupby('underlying')['ret'].transform(
    lambda x: x.rolling(30, min_periods=15).std().shift(1))

# Stock-level long-run vol (for vol ratio feature)
# past data only: expanding window ending the day before
price['stock_vol'] = price.groupby('underlying')['ret'].transform(
    lambda x: x.expanding(min_periods=15).std().shift(1))

# ── 4. Flag earnings days ──────────────────────────────────────────────────────
earn_set = set(zip(earn['underlying'], earn['date']))
price['is_earnings'] = [(r.underlying, r.date) in earn_set
                        for r in price.itertuples()]

# ── 5. Build earnings-day feature matrix ──────────────────────────────────────
edays = price[price['is_earnings']].copy().sort_values(['underlying', 'date'])

# Lagged earnings features (within stock)
edays['prev_abs'] = edays.groupby('underlying')['excess_ret'].transform(
    lambda x: x.abs().shift(1))
edays['prev_ret'] = edays.groupby('underlying')['excess_ret'].transform(
    lambda x: x.shift(1))

# Quarterly seasonality (sinusoidal encoding)
edays['month']  = edays['date'].dt.month
edays['q_sin']  = np.sin(2 * np.pi * edays['month'] / 12)
edays['q_cos']  = np.cos(2 * np.pi * edays['month'] / 12)

# Year (normalised 0→1 over 2015–2025)
edays['year_norm'] = (edays['date'].dt.year - 2015) / (2025 - 2015)

# Vol ratio: current rolling vol relative to stock's long-run vol
edays['stock_vol_ratio'] = edays['rolling_vol'] / edays['stock_vol']

# ── 6. Post-2020 filter ────────────────────────────────────────────────────────
post = edays[edays['date'] >= '2020-01-01'].copy()

# ── 7. Classify stocks into subgroups ─────────────────────────────────────────
stock_stats = post.groupby('underlying').agg(
    mean_excess=('excess_ret', 'mean'),
    mean_abs   =('excess_ret', lambda x: x.abs().mean()),
).reset_index()

med_abs = stock_stats['mean_abs'].median()
stock_stats['group_size'] = np.where(
    stock_stats['mean_abs'] > med_abs, 'High Mover', 'Low Mover')
stock_stats['group_dir'] = np.where(
    stock_stats['mean_excess'] > 0, 'Avg Positive', 'Avg Negative')

post = post.merge(
    stock_stats[['underlying', 'group_size', 'group_dir']],
    on='underlying', how='left')

FEATS = ['rolling_vol', 'prev_abs', 'stock_vol_ratio', 'q_sin', 'q_cos', 'year_norm']
post_clean = post.dropna(subset=FEATS + ['excess_ret']).copy()

print(f"Post-2020 events (full features): {len(post_clean)}")
for g in ['High Mover', 'Low Mover']:
    print(f"  {g}: {(post_clean['group_size'] == g).sum()} events")
for g in ['Avg Positive', 'Avg Negative']:
    print(f"  {g}: {(post_clean['group_dir'] == g).sum()} events")

# ── 8. TDA helper functions ────────────────────────────────────────────────────

def get_persistence(X, max_pts=300):
    """
    Compute H0 and H1 persistent homology on feature matrix X.
    Subsamples to max_pts for speed; standardises before computing.
    Returns: h0_lifetime_sum, h1_lifetime_sum, h1_count, h0_diagram, h1_diagram
    """
    if len(X) > max_pts:
        idx_s = np.random.choice(len(X), max_pts, replace=False)
        X = X[idx_s]
    Xs = StandardScaler().fit_transform(X)
    result = ripser(Xs, maxdim=1)
    h0, h1 = result['dgms'][0], result['dgms'][1]
    h0_fin   = h0[h0[:, 1] < np.inf]
    h0_life  = (h0_fin[:, 1] - h0_fin[:, 0]).sum() if len(h0_fin) else 0.0
    h1_life  = (h1[:, 1] - h1[:, 0]).sum()          if len(h1)    else 0.0
    return h0_life, h1_life, len(h1), h0, h1


def run_mapper(X):
    """
    Run KeplerMapper with PCA(2) lens.
    Returns (graph, n_nodes, n_edges).
    """
    if len(X) < 20:
        return None, 0, 0
    Xs  = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    lens = pca.fit_transform(Xs)
    mapper = km.KeplerMapper(verbose=0)
    graph  = mapper.map(
        lens, Xs,
        cover=km.Cover(n_cubes=8, perc_overlap=0.4),
        clusterer=DBSCAN(eps=0.8, min_samples=2))
    n_nodes = len(graph['nodes'])
    n_edges = sum(len(v) for v in graph['links'].values())
    return graph, n_nodes, n_edges


def takens_embed(series, lag=1):
    """Lag-1 Takens delay embedding: returns array of shape (n-lag, 2)."""
    a = np.asarray(series)
    return np.column_stack([a[:-lag], a[lag:]])


def get_takens_persistence(df):
    """
    For each stock in df, embed its earnings return sequence via Takens,
    run persistent homology, and return mean H0/H1 lifetimes across stocks.
    """
    records = []
    for _, sg in df.groupby('underlying'):
        sg = sg.sort_values('date')
        if len(sg) < 4:
            continue
        pts = takens_embed(sg['excess_ret'].values)
        if len(pts) < 3:
            continue
        h0l, h1l, h1c, _, _ = get_persistence(pts, max_pts=50)
        records.append({'h0': h0l, 'h1': h1l, 'h1c': h1c})
    df_r = pd.DataFrame(records)
    if df_r.empty:
        return 0.0, 0.0
    return df_r['h0'].mean(), df_r['h1'].mean()


def get_takens_cloud(df):
    """Return combined Takens point cloud for plotting."""
    pts = []
    for _, sg in df.groupby('underlying'):
        sg = sg.sort_values('date')
        if len(sg) >= 4:
            pts.append(takens_embed(sg['excess_ret'].values))
    return np.vstack(pts) if pts else np.zeros((1, 2))


# ── 9. Run TDA for each subgroup ──────────────────────────────────────────────
groups_size = {
    'High Mover': post_clean[post_clean['group_size'] == 'High Mover'],
    'Low Mover':  post_clean[post_clean['group_size'] == 'Low Mover'],
}
groups_dir = {
    'Avg Positive': post_clean[post_clean['group_dir'] == 'Avg Positive'],
    'Avg Negative': post_clean[post_clean['group_dir'] == 'Avg Negative'],
}

results = {}
for name, df in {**groups_size, **groups_dir}.items():
    print(f"\nProcessing: {name} (n={len(df)})...")
    X = df[FEATS].values

    h0_life, h1_life, h1_count, h0dgm, h1dgm = get_persistence(X)
    _, n_nodes, n_edges = run_mapper(X)
    tak_h0, tak_h1 = get_takens_persistence(df)

    results[name] = {
        'n':          len(df),
        'h0_life':    h0_life,
        'h1_life':    h1_life,
        'h1_count':   h1_count,
        'h0dgm':      h0dgm,
        'h1dgm':      h1dgm,
        'n_nodes':    n_nodes,
        'n_edges':    n_edges,
        'tak_h0':     tak_h0,
        'tak_h1':     tak_h1,
        'mean_abs':   df['excess_ret'].abs().mean() * 100,
        'mean_ret':   df['excess_ret'].mean() * 100,
        'vol_mean':   df['rolling_vol'].mean() * 100,
        'beat_rate':  (df['excess_ret'] > 0).mean(),
    }
    r = results[name]
    print(f"  Mean |move|: {r['mean_abs']:.3f}%  Beat rate: {r['beat_rate']:.3f}")
    print(f"  H0 life: {r['h0_life']:.3f}  H1 life: {r['h1_life']:.3f}  H1 count: {r['h1_count']}")
    print(f"  Mapper nodes: {r['n_nodes']}  edges: {r['n_edges']}")
    print(f"  Takens H0: {r['tak_h0']:.4f}  H1: {r['tak_h1']:.4f}")

# ── 10. Build figure ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
fig.suptitle(
    'TDA Analysis: Post-2020 Earnings\n'
    'High vs Low Movers  |  Avg Positive vs Avg Negative Direction',
    fontsize=14, fontweight='bold', color=NAVY)

all_groups  = ['High Mover', 'Low Mover', 'Avg Positive', 'Avg Negative']
all_colors  = [C_HIGH,       C_LOW,       C_POS,          C_NEG]
all_dfs     = [groups_size['High Mover'], groups_size['Low Mover'],
               groups_dir['Avg Positive'], groups_dir['Avg Negative']]

# ── Row 0: Persistence diagrams ───────────────────────────────────────────────
for col, (name, col_c) in enumerate(zip(all_groups, all_colors)):
    ax = axes[0, col]
    r  = results[name]
    h0_fin = r['h0dgm'][r['h0dgm'][:, 1] < np.inf]
    h1d    = r['h1dgm']
    ax.scatter(h0_fin[:, 0], h0_fin[:, 1],
               c='steelblue', s=20, alpha=0.7, label=f'H0 ({len(h0_fin)})')
    if len(h1d):
        ax.scatter(h1d[:, 0], h1d[:, 1],
                   c=col_c, s=30, marker='D', alpha=0.8,
                   label=f'H1 ({len(h1d)})')
    lim = max(
        h0_fin[:, 1].max() if len(h0_fin) else 1,
        h1d[:, 1].max()    if len(h1d)    else 1) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', lw=0.8, alpha=0.4)
    ax.set_title(
        f'{name}\n'
        f'H0={r["h0_life"]:.3f}  H1={r["h1_life"]:.3f}  nodes={r["n_nodes"]}')
    ax.set_xlabel('Birth'); ax.set_ylabel('Death')
    ax.legend(fontsize=7)

# ── Row 1: Takens delay embedding scatter ─────────────────────────────────────
for col, (name, col_c, df) in enumerate(zip(all_groups, all_colors, all_dfs)):
    ax  = axes[1, col]
    pts = get_takens_cloud(df)
    ax.scatter(pts[:, 0] * 100, pts[:, 1] * 100,
               c=col_c, s=8, alpha=0.30, edgecolors='none')
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='black', lw=0.5)
    ax.set_title(
        f'Takens Embedding — {name}\n'
        f'ret(t) vs ret(t+1) across earnings events')
    ax.set_xlabel('Earnings return t (%)')
    ax.set_ylabel('Next earnings return t+1 (%)')

# ── Row 2 left: Size group metric comparison ──────────────────────────────────
ax = axes[2, 0]
metric_keys   = ['mean_abs', 'beat_rate', 'vol_mean', 'h0_life', 'h1_life', 'n_nodes']
metric_labels = ['|Move|%', 'Beat rate', 'Roll vol%', 'H0 life', 'H1 life', 'Map nodes']
vals_H = [results['High Mover'][k] for k in metric_keys]
vals_L = [results['Low Mover'][k]  for k in metric_keys]
maxv   = [max(a, b) if max(a, b) > 0 else 1 for a, b in zip(vals_H, vals_L)]
x = np.arange(len(metric_labels)); w = 0.35
ax.bar(x - w/2, [v/m for v, m in zip(vals_H, maxv)], w,
       color=C_HIGH, alpha=0.8, label='High Mover', edgecolor='white')
ax.bar(x + w/2, [v/m for v, m in zip(vals_L, maxv)], w,
       color=C_LOW,  alpha=0.8, label='Low Mover',  edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(metric_labels, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Scaled relative to max'); ax.set_title('High vs Low Mover Metrics')
ax.legend(fontsize=8)

# ── Row 2 second: Direction group metric comparison ───────────────────────────
ax = axes[2, 1]
vals_P = [results['Avg Positive'][k] for k in metric_keys]
vals_N = [results['Avg Negative'][k]  for k in metric_keys]
maxv2  = [max(a, b) if max(a, b) > 0 else 1 for a, b in zip(vals_P, vals_N)]
ax.bar(x - w/2, [v/m for v, m in zip(vals_P, maxv2)], w,
       color=C_POS, alpha=0.8, label='Avg Positive', edgecolor='white')
ax.bar(x + w/2, [v/m for v, m in zip(vals_N, maxv2)], w,
       color=C_NEG, alpha=0.8, label='Avg Negative', edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(metric_labels, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Scaled relative to max'); ax.set_title('Avg Positive vs Negative Metrics')
ax.legend(fontsize=8)

# ── Row 2 third: Summary table ────────────────────────────────────────────────
ax = axes[2, 2]
ax.axis('off')
table_data = [
    ['Metric',        'High',  'Low',   'Avg+',  'Avg−'],
    ['n events',
     str(results['High Mover']['n']),    str(results['Low Mover']['n']),
     str(results['Avg Positive']['n']),  str(results['Avg Negative']['n'])],
    ['Mean |move|%',
     f"{results['High Mover']['mean_abs']:.2f}",  f"{results['Low Mover']['mean_abs']:.2f}",
     f"{results['Avg Positive']['mean_abs']:.2f}", f"{results['Avg Negative']['mean_abs']:.2f}"],
    ['Mean ret%',
     f"{results['High Mover']['mean_ret']:.2f}",  f"{results['Low Mover']['mean_ret']:.2f}",
     f"{results['Avg Positive']['mean_ret']:.2f}", f"{results['Avg Negative']['mean_ret']:.2f}"],
    ['Beat rate',
     f"{results['High Mover']['beat_rate']:.3f}",  f"{results['Low Mover']['beat_rate']:.3f}",
     f"{results['Avg Positive']['beat_rate']:.3f}", f"{results['Avg Negative']['beat_rate']:.3f}"],
    ['Rolling vol%',
     f"{results['High Mover']['vol_mean']:.2f}",  f"{results['Low Mover']['vol_mean']:.2f}",
     f"{results['Avg Positive']['vol_mean']:.2f}", f"{results['Avg Negative']['vol_mean']:.2f}"],
    ['H0 lifetime',
     f"{results['High Mover']['h0_life']:.3f}",  f"{results['Low Mover']['h0_life']:.3f}",
     f"{results['Avg Positive']['h0_life']:.3f}", f"{results['Avg Negative']['h0_life']:.3f}"],
    ['H1 lifetime',
     f"{results['High Mover']['h1_life']:.3f}",  f"{results['Low Mover']['h1_life']:.3f}",
     f"{results['Avg Positive']['h1_life']:.3f}", f"{results['Avg Negative']['h1_life']:.3f}"],
    ['H1 count',
     str(results['High Mover']['h1_count']),  str(results['Low Mover']['h1_count']),
     str(results['Avg Positive']['h1_count']), str(results['Avg Negative']['h1_count'])],
    ['Mapper nodes',
     str(results['High Mover']['n_nodes']),  str(results['Low Mover']['n_nodes']),
     str(results['Avg Positive']['n_nodes']), str(results['Avg Negative']['n_nodes'])],
    ['Takens H1',
     f"{results['High Mover']['tak_h1']:.4f}",  f"{results['Low Mover']['tak_h1']:.4f}",
     f"{results['Avg Positive']['tak_h1']:.4f}", f"{results['Avg Negative']['tak_h1']:.4f}"],
]
t = ax.table(cellText=table_data[1:], colLabels=table_data[0],
             loc='center', cellLoc='center')
t.auto_set_font_size(False); t.set_fontsize(8)
t.auto_set_column_width(col=list(range(5)))
for j in range(5):
    t[(0, j)].set_facecolor(NAVY)
    t[(0, j)].set_text_props(color='white', fontweight='bold')
ax.set_title('Summary Statistics by Group', pad=12, fontweight='bold')

# ── Row 2 right: Rolling vol distribution ─────────────────────────────────────
ax = axes[2, 3]
for name, col_c, ls in [('High Mover',  C_HIGH, '-'),  ('Low Mover',   C_LOW,  '--'),
                          ('Avg Positive', C_POS,  '-.'), ('Avg Negative', C_NEG,  ':')]:
    grp = (post_clean[post_clean['group_size'] == name]
           if name in groups_size
           else post_clean[post_clean['group_dir'] == name])
    vol = grp['rolling_vol'].dropna() * 100
    ax.hist(vol, bins=40, density=True, alpha=0.30, color=col_c, label=name)
    ax.axvline(vol.mean(), color=col_c, lw=2, ls=ls)
ax.set_title('Pre-Earnings Rolling Vol Distribution\nVertical lines = group means')
ax.set_xlabel('30-day Rolling Vol (%)'); ax.set_ylabel('Density')
ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig('fig_tda_subgroups.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("\nSaved: fig_tda_subgroups.png")
