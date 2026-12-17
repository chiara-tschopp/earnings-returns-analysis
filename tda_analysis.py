"""
Topological Data Analysis of Earnings Day Returns
==================================================
Three tools, each serving a distinct analytical purpose:

1. MAPPER             – explore non-linear cluster structure in the
                        pre-earnings feature space using PCA lens.
                        Reveals natural event groupings (e.g., high-vol
                        surprise events) that k-means/PCA alone miss.

2. PERSISTENT HOMOLOGY (Ripser)
   2a. Stock-space    – 100 stocks as points in their 40-event earnings
                        return fingerprint. H0 counts natural stock clusters.
   2b. Feature-space  – H0/H1 on pre-earnings feature matrix. Principled
                        cluster count + cycle detection.

3. DELAY-EMBEDDING TDA (Takens)
                      – Per earnings event, embed the 10-day pre-earnings
                        log-return path as a 2D point cloud (lag-1 delay).
                        H0 + H1 persistence become predictive features,
                        capturing path *shape* (smooth trend vs oscillation).
                        We compare Ridge regression with and without these
                        TDA features.

All returns are LOG returns.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

from ripser import ripser as rips
import kmapper as km

C_BLUE   = '#2C5F8A'
C_RED    = '#C0392B'
C_GREEN  = '#27AE60'
C_ORANGE = '#E67E22'
C_GREY   = '#7F8C8D'
C_PURPLE = '#8E44AD'

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linestyle': '--',
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.titlesize': 11, 'axes.labelsize': 9,
})

FIGDIR = "."   # run from the repository root

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & COMPUTE LOG RETURNS
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data...")
price = pd.read_csv(f'{FIGDIR}/price_data.csv', parse_dates=['date'])
idx   = pd.read_csv(f'{FIGDIR}/index_data.csv', parse_dates=['date'])
earn  = pd.read_csv(f'{FIGDIR}/earnings_dates.csv', parse_dates=['date'])

price = price.sort_values(['underlying', 'date'])
price['ret'] = price.groupby('underlying')['close_price'].transform(
    lambda x: np.log(x / x.shift(1)))

idx = idx.sort_values('date')
idx['idx_ret'] = np.log(idx['close_price'] / idx['close_price'].shift(1))
price = price.join(idx.set_index('date')['idx_ret'], on='date')
price['excess_ret'] = price['ret'] - price['idx_ret']

# rolling vol BEFORE filtering (so the earnings slice inherits it)
# shift(1): the window must END the day before earnings. Without it the
# earnings-day return is inside its own predictor (look-ahead).
price['rolling_vol'] = price.groupby('underlying')['ret'].transform(
    lambda x: x.rolling(30, min_periods=15).std().shift(1))

# integer date rank per stock (used for window extraction later)
price['date_rank'] = price.groupby('underlying')['date'].rank(method='first').astype(int)

# flag earnings days via merge (fast — avoids itertuples over 250k rows)
earn_keys = earn.copy()
earn_keys['is_earnings'] = True
price = price.merge(earn_keys[['underlying','date','is_earnings']],
                    on=['underlying','date'], how='left')
price['is_earnings'] = price['is_earnings'].eq(True)   # NaN -> False, true bool dtype

edays = price[price['is_earnings']].copy()
ndays = price[~price['is_earnings'] & price['ret'].notna()].copy()
print(f"  Earnings events: {len(edays)}  |  Non-earnings: {len(ndays)}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. BUILD FEATURE MATRIX  (pre-earnings information only)
# ══════════════════════════════════════════════════════════════════════════════
# Past-only version of "how much does this stock move on earnings vs normally":
# mean |move| over EARLIER earnings / expanding non-earnings std up to the day
# before. (A full-sample ratio would include this and future earnings moves.)
price['ne_std_past'] = (price['ret'].where(~price['is_earnings'])
    .groupby(price['underlying'])
    .transform(lambda x: x.expanding(min_periods=15).std().shift(1)))
edays = edays.join(price['ne_std_past'])

edays_s = edays.sort_values(['underlying','date']).copy()
edays_s['prev_abs'] = edays_s.groupby('underlying')['ret'].transform(
    lambda x: x.abs().shift(1))
past_move = edays_s.groupby('underlying')['ret'].transform(
    lambda x: x.abs().shift(1).expanding().mean())
edays_s['stock_vol_ratio'] = past_move / edays_s['ne_std_past']

edays_s['year']      = edays_s['date'].dt.year
edays_s['quarter']   = edays_s['date'].dt.quarter
edays_s['q_sin']     = np.sin(2 * np.pi * edays_s['quarter'] / 4)
edays_s['q_cos']     = np.cos(2 * np.pi * edays_s['quarter'] / 4)
edays_s['year_norm'] = ((edays_s['year'] - edays_s['year'].min()) /
                         (edays_s['year'].max() - edays_s['year'].min()))
edays_s['abs_move']  = edays_s['ret'].abs()

FEATURES = ['rolling_vol','prev_abs','stock_vol_ratio','q_sin','q_cos','year_norm']
df = edays_s[FEATURES + ['ret','abs_move','excess_ret',
                          'underlying','date','quarter']].dropna()
print(f"Feature matrix: {df.shape}  ({len(df)} events with all features)")

scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES].values)
y_abs = df['abs_move'].values

# ══════════════════════════════════════════════════════════════════════════════
# 3. MAPPER  (PCA lens — fast, interpretable)
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Mapper ──")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
print(f"  PCA variance explained: PC1={pca.explained_variance_ratio_[0]:.3f}  "
      f"PC2={pca.explained_variance_ratio_[1]:.3f}")

mapper  = km.KeplerMapper(verbose=0)
lens    = mapper.fit_transform(X_pca, projection=[0,1])
graph   = mapper.map(
    lens, X,
    clusterer=__import__('sklearn.cluster', fromlist=['DBSCAN']).DBSCAN(
        eps=0.6, min_samples=5),
    cover=km.Cover(n_cubes=12, perc_overlap=0.4)
)

node_ids   = list(graph['nodes'].keys())
node_means = [df.iloc[graph['nodes'][n]]['abs_move'].mean() for n in node_ids]
node_sizes = [len(graph['nodes'][n]) for n in node_ids]
node_q_mix = [df.iloc[graph['nodes'][n]]['quarter'].value_counts(normalize=True).to_dict()
               for n in node_ids]
print(f"  Mapper graph: {len(node_ids)} nodes")
print(f"  Node |move| range: {min(node_means)*100:.2f}% – {max(node_means)*100:.2f}%")

# Manual layout via networkx
import networkx as nx
G = nx.Graph()
for n in node_ids: G.add_node(n)
for e in graph['links']:
    for t in graph['links'][e]: G.add_edge(e, t)

# Position = mean PCA coord of members
node_pos = {n: X_pca[graph['nodes'][n]].mean(axis=0) for n in node_ids}

# High- vs low-move cluster characterisation
hi_thresh = np.percentile(node_means, 75)
lo_thresh = np.percentile(node_means, 25)
hi_idx = list({i for n,m in zip(node_ids,node_means) if m>=hi_thresh for i in graph['nodes'][n]})
lo_idx = list({i for n,m in zip(node_ids,node_means) if m<=lo_thresh for i in graph['nodes'][n]})
hi_df  = df.iloc[hi_idx]; lo_df = df.iloc[lo_idx]

print("\n  Mapper cluster comparison (high vs low move):")
print(f"  {'Feature':20s}  {'High-move':>12s}  {'Low-move':>12s}  {'Diff':>10s}")
for f in FEATURES:
    h, l = hi_df[f].mean(), lo_df[f].mean()
    print(f"  {f:20s}  {h:12.4f}  {l:12.4f}  {h-l:+10.4f}")

# ── Mapper figure ─────────────────────────────────────────────────────────────
fig5, ax = plt.subplots(figsize=(11, 7))
fig5.suptitle('Mapper Graph — Earnings Event Feature Space\n'
              'Lens: PCA(pre-earnings vol, prev move, stock vol-ratio, quarter, year)',
              fontsize=12, fontweight='bold', color='#2C3E50')

nx.draw_networkx_edges(G, node_pos, ax=ax, alpha=0.35,
                       edge_color='#AAA', width=1.2)
sc = nx.draw_networkx_nodes(G, node_pos, ax=ax,
                             node_color=node_means,
                             node_size=[max(40, s*9) for s in node_sizes],
                             cmap='RdYlGn_r', vmin=0.02, vmax=0.12, alpha=0.9)
plt.colorbar(sc, ax=ax, label='Node mean |log return| on earnings day', shrink=0.7)

# annotate top-3 highest-move nodes
for mean_m, nid in sorted(zip(node_means, node_ids), reverse=True)[:3]:
    x, y = node_pos[nid]
    ax.annotate(f'{mean_m*100:.1f}%', xy=(x,y), fontsize=7,
                color='darkred', fontweight='bold',
                xytext=(5,5), textcoords='offset points')

ax.set_title('Node size ∝ # events  ·  Color = mean |earnings move|\n'
             'Connected nodes share events (overlapping cover)',
             fontsize=9, color=C_GREY)
ax.axis('off')
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig5_mapper.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Fig 5 (Mapper) saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 4. PERSISTENT HOMOLOGY
#    4a. Stock-space (100 × 40 matrix)
#    4b. Feature-space (500-event subsample)
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Persistent homology ──")

# 4a. Stock-space
pivot = (edays_s.sort_values(['underlying','date'])
         .assign(ev_num=lambda d: d.groupby('underlying').cumcount())
         .pivot_table(index='underlying', columns='ev_num', values='ret'))
pivot = pivot.fillna(pivot.median())
X_stocks = StandardScaler().fit_transform(pivot.values)
print(f"  Stock-space matrix: {X_stocks.shape}")

dgm_stk   = rips(X_stocks, maxdim=1, coeff=2)['dgms']
h0s, h1s  = dgm_stk[0], dgm_stk[1]
h0s_fin   = h0s[np.isfinite(h0s[:,1])]
h1s_fin   = h1s[np.isfinite(h1s[:,1])] if len(h1s) > 0 else np.array([]).reshape(0,2)
noise_s   = np.percentile(h0s_fin[:,1] - h0s_fin[:,0], 50)
sig_h0_s  = h0s_fin[(h0s_fin[:,1]-h0s_fin[:,0]) > noise_s]
sig_h1_s  = h1s_fin[(h1s_fin[:,1]-h1s_fin[:,0]) > noise_s] if len(h1s_fin) > 0 else []
print(f"  Significant H0 (stock clusters): {len(sig_h0_s)}")
print(f"  Significant H1 (loops):          {len(sig_h1_s)}")

# 4b. Feature-space subsample
np.random.seed(42)
idx_samp  = np.random.choice(len(X), min(500, len(X)), replace=False)
dgm_feat  = rips(X[idx_samp], maxdim=1, coeff=2)['dgms']
h0f, h1f  = dgm_feat[0], dgm_feat[1]
h0f_fin   = h0f[np.isfinite(h0f[:,1])]
h1f_fin   = h1f[np.isfinite(h1f[:,1])] if len(h1f) > 0 else np.array([]).reshape(0,2)
noise_f   = np.percentile(h0f_fin[:,1] - h0f_fin[:,0], 50)
sig_h0_f  = h0f_fin[(h0f_fin[:,1]-h0f_fin[:,0]) > noise_f]
sig_h1_f  = h1f_fin[(h1f_fin[:,1]-h1f_fin[:,0]) > noise_f] if len(h1f_fin) > 0 else []
print(f"  Significant H0 (event clusters): {len(sig_h0_f)}")
print(f"  Significant H1 (loops):          {len(sig_h1_f)}")

# ── Persistence diagram figure ────────────────────────────────────────────────
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))
fig6.suptitle('Persistent Homology — Stock Space & Feature Space',
              fontsize=13, fontweight='bold', color='#2C3E50')

def barcode_plot(ax, h0_fin, noise, title):
    bars = sorted(zip(h0_fin[:,1]-h0_fin[:,0], h0_fin[:,0], h0_fin[:,1]),
                  reverse=True)[:30]
    for i, (pers, b, d) in enumerate(bars):
        ax.barh(i, d-b, left=b, height=0.6,
                color=C_RED if pers > noise else C_GREY, alpha=0.8)
    ax.axvline(noise, color='black', lw=1.5, ls='--',
               label=f'Noise floor={noise:.3f}')
    ax.set_title(title); ax.set_xlabel('Filtration radius')
    ax.set_ylabel('Bar rank (by persistence)'); ax.legend(fontsize=8)

def pers_diagram(ax, h0_fin, h1_fin, title):
    ax.scatter(h0_fin[:,0], h0_fin[:,1], c=C_BLUE, s=20, alpha=0.6,
               label=f'H0 ({len(h0_fin)})')
    if len(h1_fin) > 0:
        ax.scatter(h1_fin[:,0], h1_fin[:,1], c=C_RED, s=25, alpha=0.7,
                   marker='^', label=f'H1 ({len(h1_fin)})')
    lim = max(h0_fin[:,1].max(), 0.1) * 1.05
    ax.plot([0,lim],[0,lim],'k--',lw=1,alpha=0.5,label='Diagonal')
    ax.set_title(title); ax.set_xlabel('Birth'); ax.set_ylabel('Death')
    ax.legend(fontsize=8)

barcode_plot(axes[0,0], h0s_fin, noise_s,
             f'H0 Barcode — Stock Space\n{len(sig_h0_s)} significant → ~{len(sig_h0_s)} stock clusters')
pers_diagram(axes[0,1], h0s_fin, h1s_fin,
             'Persistence Diagram — Stock Space\n(far from diagonal = robust feature)')
barcode_plot(axes[1,0], h0f_fin, noise_f,
             f'H0 Barcode — Feature Space (500 events)\n{len(sig_h0_f)} significant → ~{len(sig_h0_f)} event clusters')
pers_diagram(axes[1,1], h0f_fin, h1f_fin,
             'Persistence Diagram — Feature Space')

plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig6_persistence.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Fig 6 (Persistence) saved.")

# ══════════════════════════════════════════════════════════════════════════════
# 5. DELAY-EMBEDDING TDA (Takens)  — path shape as predictor
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Delay-embedding TDA (Takens) ──")
WINDOW = 10

earn_r = earn.merge(
    price[['underlying','date','date_rank']].rename(columns={'date_rank':'earn_rank'}),
    on=['underlying','date'], how='inner')

# fast dict lookup: (stock, date_rank) -> ret
ret_dict = dict(zip(zip(price['underlying'], price['date_rank']), price['ret']))

def delay_embed(seq, lag=1):
    a = np.array(seq)
    return np.column_stack([a[:-lag], a[lag:]])

def tda_feats(pts):
    dgm  = rips(pts, maxdim=1, coeff=2)['dgms']
    h0   = dgm[0]; h0f = h0[np.isfinite(h0[:,1])]
    h0p  = h0f[:,1]-h0f[:,0] if len(h0f) else np.array([0.])
    h1   = dgm[1]; h1f = h1[np.isfinite(h1[:,1])] if len(h1) else np.array([]).reshape(0,2)
    h1p  = h1f[:,1]-h1f[:,0] if len(h1f) else np.array([0.])
    return h0p.max(), h0p.sum(), h1p.max(), h1p.sum(), int((h1p>1e-6).sum())

rows = []
for row in earn_r.itertuples(index=False):
    stk, edate, er = row.underlying, row.date, row.earn_rank
    rets = [ret_dict.get((stk, er-lag)) for lag in range(WINDOW,0,-1)]
    rets = [r for r in rets if r is not None and not np.isnan(r)]
    if len(rets) < 5: continue
    pts  = delay_embed(rets)
    if len(pts) < 3:  continue
    h0mx,h0tot,h1mx,h1tot,n1 = tda_feats(pts)
    rows.append({'underlying':stk,'date':edate,
                 'tda_h0_max':h0mx,'tda_h0_total':h0tot,
                 'tda_h1_max':h1mx,'tda_h1_total':h1tot,'tda_n_h1':n1})

tda_df = pd.DataFrame(rows)
print(f"  TDA features computed for {len(tda_df)} events")

# Correlations
df_m = df.merge(tda_df, on=['underlying','date'], how='inner')
print(f"  Merged dataset: {len(df_m)} events\n")
print("  Correlations with |earnings log return|:")
print(f"  {'Feature':22s}  {'r':>7s}  {'p':>10s}")
for col in ['tda_h0_max','tda_h0_total','tda_h1_max','tda_h1_total','tda_n_h1']:
    r, p = stats.pearsonr(df_m[col], df_m['abs_move'])
    print(f"  {col:22s}  {r:+7.3f}  {p:10.4f}")
r_vol, _ = stats.pearsonr(df_m['rolling_vol'], df_m['abs_move'])
print(f"  {'rolling_vol (baseline)':22s}  {r_vol:+7.3f}  (reference)")

# ══════════════════════════════════════════════════════════════════════════════
# 6. REGRESSION COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Regression comparison (5-fold CV R²) ──")
sc2   = StandardScaler()
y_reg = df_m['abs_move'].values
BASE  = ['rolling_vol','prev_abs','stock_vol_ratio','q_sin','q_cos']
TDA_F = BASE + ['tda_h0_max','tda_h1_total','tda_n_h1']

X_b = sc2.fit_transform(df_m[BASE].values)
X_t = sc2.fit_transform(df_m[TDA_F].values)
mdl = Ridge(alpha=1.0)
cv_b = cross_val_score(mdl, X_b, y_reg, cv=5, scoring='r2')
cv_t = cross_val_score(mdl, X_t, y_reg, cv=5, scoring='r2')
print(f"  Baseline R²    : {cv_b.mean():.4f} ± {cv_b.std():.4f}")
print(f"  TDA-augmented  : {cv_t.mean():.4f} ± {cv_t.std():.4f}")
print(f"  Improvement    : {(cv_t.mean()-cv_b.mean())*100:+.2f} pp")

# Walk-forward by year: train on all earlier years, test on the next one.
# R² is measured against the training-sample mean, the only mean known then.
def walk_forward_r2(cols, first_test_year=2019):
    yr = df_m['date'].dt.year
    sse = sst = 0.0
    for y in range(first_test_year, yr.max() + 1):
        tr, te = df_m[yr < y], df_m[yr == y]
        sc = StandardScaler().fit(tr[cols])
        fit = Ridge(alpha=1.0).fit(sc.transform(tr[cols]), tr['abs_move'])
        sse += ((te['abs_move'] - fit.predict(sc.transform(te[cols]))) ** 2).sum()
        sst += ((te['abs_move'] - tr['abs_move'].mean()) ** 2).sum()
    return 1 - sse / sst

print("  Walk-forward R² (2019-2025): "
      f"baseline {walk_forward_r2(BASE):.4f}  TDA-augmented {walk_forward_r2(TDA_F):.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 7. FIGURE — TDA predictive features
# ══════════════════════════════════════════════════════════════════════════════
fig7, axes = plt.subplots(2, 3, figsize=(18, 11))
fig7.suptitle('Delay-Embedding TDA: Path Shape as Predictor of Earnings Move',
              fontsize=13, fontweight='bold', color='#2C3E50')

earn_rank_lu = earn_r.set_index(['underlying','date'])['earn_rank']

def pre_path(stk, edate):
    er   = earn_rank_lu.get((stk, edate))
    if er is None: return []
    rets = [ret_dict.get((stk, er-lag)) for lag in range(WINDOW,0,-1)]
    return [r for r in rets if r is not None and not np.isnan(r)]

# Example events
hi3 = df_m.nlargest(5,'abs_move').iloc[0]
lo3 = df_m.nsmallest(5,'abs_move').iloc[0]

for col_i, (ev, label, color) in enumerate([
    (hi3, 'Large-move event', C_RED),
    (lo3, 'Small-move event', C_BLUE),
]):
    rets = pre_path(ev['underlying'], ev['date'])
    pts  = delay_embed(rets) if len(rets) >= 3 else None

    ax = axes[0, col_i]
    if rets:
        ax.plot(range(len(rets)), np.array(rets)*100, 'o-', color=color, lw=2, ms=5)
        ax.axhline(0, color='black', lw=0.8, alpha=0.4)
        ax.set_title(f'{label}: {ev["underlying"]} @ {pd.Timestamp(ev["date"]).date()}\n'
                     f'actual move: {ev["abs_move"]*100:.1f}%  |  '
                     f'pre-vol: {ev["rolling_vol"]*100:.1f}%')
        ax.set_xlabel('Days before earnings (1=most recent)')
        ax.set_ylabel('Log return (%)')

    ax2 = axes[1, col_i]
    if pts is not None and len(pts) >= 3:
        ax2.scatter(pts[:,0]*100, pts[:,1]*100, color=color, s=50,
                    alpha=0.85, edgecolors='white', zorder=3)
        ax2.set_title(f'Lag-1 delay embedding — {label.split("-")[0].strip()} move\n'
                      f'H1 persistence: {ev["tda_h1_total"]:.4f}  '
                      f'(more loops = more oscillation)')
        ax2.set_xlabel('r(t) %'); ax2.set_ylabel('r(t+1) %')
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(pts)
            for s in hull.simplices:
                ax2.plot(pts[s,0]*100, pts[s,1]*100, '--', color=color, lw=1, alpha=0.45)
        except Exception: pass

# H1 total vs |move|
ax = axes[0, 2]
ax.scatter(df_m['tda_h1_total'], df_m['abs_move']*100,
           alpha=0.15, s=12, color=C_PURPLE, edgecolors='none')
m, b = np.polyfit(df_m['tda_h1_total'], df_m['abs_move']*100, 1)
xl = np.linspace(df_m['tda_h1_total'].min(), df_m['tda_h1_total'].max(), 100)
r_h1, p_h1 = stats.pearsonr(df_m['tda_h1_total'], df_m['abs_move'])
ax.plot(xl, m*xl+b, color=C_RED, lw=2,
        label=f'r={r_h1:.3f}  p={p_h1:.4f}')
ax.set_title('H1 Total Persistence vs Earnings Move Size\n'
             'H1 = cycles in pre-earnings path (oscillation intensity)')
ax.set_xlabel('H1 Total Persistence'); ax.set_ylabel('|Earnings Log Return| (%)')
ax.legend(fontsize=8)

# R² bar chart
ax = axes[1, 2]
models = ['Baseline\n(pre-vol + prev_move\n+ stock vol-ratio + quarter)',
          'TDA-augmented\n(+ H0_max + H1_total\n+ n_H1_bars)']
means  = [cv_b.mean(), cv_t.mean()]
errs   = [cv_b.std(),  cv_t.std()]
bars   = ax.bar(models, means, yerr=errs, color=[C_BLUE, C_PURPLE],
                alpha=0.8, edgecolor='white', capsize=6, width=0.5)
for bar, mv in zip(bars, means):
    ax.text(bar.get_x()+bar.get_width()*0.27, mv+0.002,
            f'R²={mv:.4f}', ha='center', fontsize=9, fontweight='bold')
delta = cv_t.mean() - cv_b.mean()
ax.annotate(f'Δ = {delta*100:+.2f} pp', xy=(1, cv_t.mean()),
            xytext=(0.42, max(m + e for m, e in zip(means, errs)) * 1.15), fontsize=9, color=C_PURPLE,
            fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=C_PURPLE, lw=1.5))
ax.set_title('5-Fold CV R²: |Earnings Move| Prediction')
ax.set_ylabel('Cross-validated R²')
ax.axhline(0, color='black', lw=0.8)
span = max(m + e for m, e in zip(means, errs))
ax.set_ylim(min(0, min(m - e for m, e in zip(means, errs))) * 1.15, span * 1.35)

plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig7_tda_predictive.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Fig 7 (TDA predictive) saved.")

print("\n══ TDA Analysis complete ══")
