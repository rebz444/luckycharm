"""Item 1 — Anchor identification via THREE convergent readouts.

For each mouse we produce an anchor call from three independent readouts that must agree
for the call to be "confirmed":

  1a CV          : lowest median session-CV anchor (timing_anchor_cv reproduction), with a
                   session-cluster bootstrap CI and a per-mouse "best beats runner-up"
                   Wilcoxon (strong vs weak call).
  1b Hazard shape: response-hazard of the decision from each anchor (right-censoring
                   misses); the anchor with the most structured *interior* anticipatory
                   peak (peakedness index PI). A first-bin-only spike flags reactive-dominant.
  1c Weber/scalar: within the CV-winning anchor, does SD scale with mean across bg_length
                   bins (scalar timing)? slope k>0 and flat CV-trend rho ~ 0.

Output: results/anchor_id_per_mouse.csv (the 31-mouse x readout agreement matrix) and
figures anchor_id_cv_heatmap.png, anchor_id_hazard.png, anchor_id_agreement.png.

NOTE on the state-tagged anchors (last_BG_lick, last_consumption_lick): these are defined
only on a conditioned trial subset (BG-lick anchor: not-good trials only). Their CV is
therefore over a different denominator than cue_on/cue_off. The clean, matched-subset test
is Item 5 (conditional_anchor.py); here we report the raw 7-anchor result and flag this.

Run:  python analysis/fig2/anchor_id.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, wilcoxon

import anchors as A
import common as C

HAZ_BIN = 0.1            # s, common hazard bin width
HAZ_SIGMA = 1           # gaussian smoothing (bins) for the shape metric
N_BG_BINS = 5           # bg_length quantile bins for the Weber check
BOOT_B = 2000

SESSION_KEY = 'last_third'      # primary condition
FILTER_GOOD = False


# =============================================================================
# 1a — CV readout
# =============================================================================

def cv_readout(filt):
    session_cvs = A.per_session_cv(filt)
    pm = A.per_mouse_cv(session_cvs)
    refs = A.refs_in(filt)

    rows = []
    for mouse, r in pm.iterrows():
        best, runner, p = A.best_beats_runnerup(session_cvs, mouse)
        lo_b, hi_b = A.bootstrap_median_cv_ci(session_cvs, mouse, best, B=BOOT_B)
        lo_r, hi_r = (A.bootstrap_median_cv_ci(session_cvs, mouse, runner, B=BOOT_B)
                      if runner else (np.nan, np.nan))
        rows.append({
            'mouse': mouse, 'group': r['group'],
            'cv_call': best, 'cv_runner': runner,
            'cv_best': r.get(best, np.nan), 'cv_runner_val': r.get(runner, np.nan),
            'cv_best_ci_lo': lo_b, 'cv_best_ci_hi': hi_b,
            'cv_runner_ci_lo': lo_r, 'cv_runner_ci_hi': hi_r,
            'cv_wilcoxon_p': p,
            # strong if the runner-up CI lower bound exceeds the best CI upper bound,
            # or the paired Wilcoxon is significant.
            'cv_strong': bool((np.isfinite(p) and p < 0.05) or
                              (np.isfinite(hi_b) and np.isfinite(lo_r) and lo_r > hi_b)),
            **{f'cv_{ref}': r.get(ref, np.nan) for ref in refs},
        })
    return pd.DataFrame(rows), session_cvs, pm, refs


# =============================================================================
# 1b — Hazard-shape readout
# =============================================================================

def _hazard_pi(times, events, t_max):
    """Return (centers, smoothed_hazard, PI_interior, t_peak, edge_ratio).

    PI_interior = (peak - baseline)/(peak + baseline) over interior bins (excl first/last 2);
    edge_ratio  = first-bin hazard / global peak (high => reactive spike at the anchor).
    """
    if not np.isfinite(t_max) or t_max <= HAZ_BIN * 6:
        return None
    edges = np.arange(0.0, t_max + HAZ_BIN, HAZ_BIN)
    centers, hz = A.empirical_hazard(times, events, edges)
    if centers.size < 7:
        return None
    sm = gaussian_filter1d(hz, sigma=HAZ_SIGMA)
    interior = slice(2, -2)
    base = np.median(sm)
    peak = sm[interior].max()
    pi = (peak - base) / (peak + base) if (peak + base) > 0 else np.nan
    t_peak = centers[interior][int(np.argmax(sm[interior]))]
    edge_ratio = sm[0] / sm.max() if sm.max() > 0 else np.nan
    return centers, sm, float(pi), float(t_peak), float(edge_ratio)


def hazard_readout(haz_df, cv_calls, refs):
    """Hazard CORROBORATION of the CV call (not an independent 7-way classifier).

    For each mouse: does the CV-winning anchor show a more structured anticipatory
    hazard (higher PI) than cue_off? And is the cue_off hazard reactive-shaped (a
    first-bin spike, edge_ratio high) vs timed (rising)? The per-anchor PI is still
    stored for transparency, but the headline is the corroboration boolean — the
    argmax-PI over all 7 anchors is too noisy (sparse anchors spuriously peak).
    """
    call_map = cv_calls.set_index('mouse')['cv_call'].to_dict()
    rows, curves = [], {}
    for (group, mouse), g in haz_df.groupby(['group', 'mouse']):
        per_anchor = {}
        for ref in refs:
            col = A.TIMING_REFS[ref]
            sub = g[[col, 'miss_trial']]
            sub = sub[sub[col].notna()]
            if len(sub) < A.MIN_TRIALS:
                continue
            times = sub[col].values
            events = (~sub['miss_trial'].astype(bool)).astype(int).values
            hits = times[events == 1]
            t_max = np.quantile(hits, 0.95) if hits.size else np.nan
            res = _hazard_pi(times, events, t_max)
            if res is None:
                continue
            centers, sm, pi, t_peak, edge = res
            per_anchor[ref] = dict(pi=pi, t_peak=t_peak, edge=edge)
            curves[(mouse, ref)] = (centers, sm)
        if not per_anchor:
            continue
        cvref = call_map.get(mouse)
        pi_win = per_anchor.get(cvref, {}).get('pi', np.nan)
        cueoff = per_anchor.get('cue_off', {})
        pi_cueoff, edge_cueoff = cueoff.get('pi', np.nan), cueoff.get('edge', np.nan)
        rows.append({
            'mouse': mouse, 'group': group,
            'hazard_pi_win': pi_win, 'hazard_pi_cueoff': pi_cueoff,
            'hazard_supports': bool(np.isfinite(pi_win) and np.isfinite(pi_cueoff)
                                    and pi_win > pi_cueoff),
            'cueoff_edge_ratio': edge_cueoff,
            'cueoff_reactive': bool(np.isfinite(edge_cueoff) and edge_cueoff > 0.7),
            **{f'hpi_{r}': per_anchor[r]['pi'] for r in per_anchor},
        })
    return pd.DataFrame(rows), curves


# =============================================================================
# 1c — Weber / scalar-timing readout (within the CV-winning anchor)
# =============================================================================

def weber_readout(filt, cv_calls):
    """Scalar-timing check within the CV-winning anchor: does SD scale with mean?

    Uses the natural across-session variation in the anchor's mean interval (each
    session = one (mean, SD) point). Scalar timing (Weber) predicts SD = k*mean with
    k>0 and a flat CV across sessions (|rho|~0). A positive intercept c>0 is the
    expected fixed-latency floor of the two-programs mixture, not a violation.
    """
    rows = []
    for _, r in cv_calls.iterrows():
        mouse, ref = r['mouse'], r['cv_call']
        col = A.TIMING_REFS[ref]
        g = filt[filt['mouse'] == mouse][['dir', col]].dropna()
        per_sess = g.groupby('dir')[col].agg(['mean', 'std', 'count'])
        per_sess = per_sess[per_sess['count'] >= A.MIN_SESS_TRIALS].dropna()
        if len(per_sess) < 4:
            rows.append({'mouse': mouse, 'weber_k': np.nan, 'weber_c': np.nan,
                         'weber_cvtrend_rho': np.nan, 'weber_scalar': False})
            continue
        k, c = np.polyfit(per_sess['mean'], per_sess['std'], 1)
        cvs = per_sess['std'] / per_sess['mean']
        rho, _ = spearmanr(per_sess['mean'], cvs)
        rows.append({'mouse': mouse, 'weber_k': float(k), 'weber_c': float(c),
                     'weber_cvtrend_rho': float(rho),
                     'weber_scalar': bool(k > 0 and abs(rho) < 0.5)})
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

def plot_cv_heatmap(pm, cv_calls, refs):
    pm = pm.sort_values(['group', 'cue_on'])
    strong = cv_calls.set_index('mouse')['cv_strong'].to_dict()
    fig, ax = plt.subplots(figsize=(8.5, max(7, 0.32 * len(pm))))
    data = pm[refs].values.astype(float)
    vmax = np.nanquantile(data, 0.95)
    im = ax.imshow(data, aspect='auto', cmap='viridis_r', vmin=0, vmax=vmax)
    ax.set_xticks(range(len(refs)))
    ax.set_xticklabels(refs, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(pm)))
    ax.set_yticklabels([f"{m} ({g}){'*' if strong.get(m) else ''}"
                        for m, g in zip(pm.index, pm['group'])], fontsize=6)
    # mark best_ref per row
    for i, (_, r) in enumerate(pm.iterrows()):
        j = refs.index(r['best_ref'])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor='red', lw=1.5))
    fig.colorbar(im, ax=ax, label=f'median CV (capped {vmax:.2f})')
    ax.set_title('Item 1a — per-mouse median CV by anchor\n'
                 'red box = best (lowest-CV) anchor; * = strong call', fontsize=10)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_id_cv_heatmap.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


def plot_group_hazards(haz_df, curves, refs):
    show = [r for r in ['cue_off', 'cue_on', 'last_BG_lick', 'last_consumption_lick']
            if r in refs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    grid = np.arange(0.05, 12, HAZ_BIN)
    for ax, group in zip(axes, C.GROUP_ORDER):
        mice = haz_df[haz_df['group'] == group]['mouse'].unique()
        ymax = 0.0
        for ref in show:
            stacked = [np.interp(grid, *curves[(m, ref)], left=np.nan, right=np.nan)
                       for m in mice if (m, ref) in curves]
            if not stacked:
                continue
            with np.errstate(invalid='ignore'):
                mean = np.nanmean(np.vstack(stacked), axis=0)
            ax.plot(grid, mean, lw=2, label=ref)
            ymax = max(ymax, np.nanmax(mean))
        # reward gain-rate p'(t) overlay (cue_off frame), scaled to axis height
        pgrad = 0.3 * np.exp(-grid / 3.0)
        ax.plot(grid, pgrad / pgrad.max() * ymax, 'k:', lw=1,
                alpha=0.6, label="p'(t) (cue_off)")
        ax.axvline(C.OPTIMA[group], color='red', ls='--', lw=1, alpha=0.7)
        ax.set_title(f'{C.GROUP_LABELS[group]} — mean response hazard by anchor')
        ax.set_xlabel('time since anchor (s)'); ax.set_ylabel('hazard')
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_id_hazard.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


def plot_agreement(merged, refs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # left: CV call counts per group
    ax = axes[0]
    width = 0.38
    order = [r for r in refs]
    x = np.arange(len(order))
    for j, group in enumerate(C.GROUP_ORDER):
        counts = merged[merged['group'] == group]['cv_call'].value_counts()
        ax.bar(x + (j - 0.5) * width, [counts.get(r, 0) for r in order], width,
               color=C.PALETTE[group], alpha=0.85, label=C.GROUP_LABELS[group])
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=40, ha='right', fontsize=7)
    ax.set_ylabel('n mice'); ax.set_title('Item 1a — CV anchor call'); ax.legend(fontsize=8)
    # right: convergence — strong CV call, hazard supports, weber scalar
    ax = axes[1]
    metrics = ['cv_strong', 'hazard_supports', 'weber_scalar']
    for j, group in enumerate(C.GROUP_ORDER):
        sub = merged[merged['group'] == group]
        vals = [sub[m].sum() for m in metrics]
        ax.bar(np.arange(len(metrics)) + (j - 0.5) * width, vals, width,
               color=C.PALETTE[group], alpha=0.85, label=C.GROUP_LABELS[group])
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(['CV strong', 'hazard\nsupports CV', 'Weber\nscalar'], fontsize=8)
    ax.set_ylabel('n mice'); ax.set_title('Item 1 — readout convergence')
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_id_agreement.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


# =============================================================================
# Main
# =============================================================================

def main():
    df = A.load_anchor_trials()
    sset = C.SESSION_SETS[SESSION_KEY](df)
    filt = A.filter_trials(sset, good_only=FILTER_GOOD)
    haz_set = A.filter_trials(sset, good_only=FILTER_GOOD, keep_miss=True)
    print(f"\n[Item 1] condition = {SESSION_KEY} / "
          f"{'good_only' if FILTER_GOOD else 'all_trials'}; "
          f"{len(filt):,} hit trials, {len(haz_set):,} incl. misses")

    # 1a CV
    cv_calls, session_cvs, pm, refs = cv_readout(filt)
    print("\n=== 1a CV — best_ref counts by group ===")
    print(cv_calls.groupby('group')['cv_call'].value_counts())
    print(f"strong calls: {cv_calls['cv_strong'].sum()}/{len(cv_calls)}")
    print("mean median-CV by anchor x group (cue_off should be worst):")
    print(pm.groupby('group')[refs].mean().round(3).T.to_string())

    # 1b hazard (corroboration of the CV call vs cue_off)
    haz_calls, curves = hazard_readout(haz_set, cv_calls, refs)
    print("\n=== 1b Hazard — corroboration of CV call vs cue_off ===")
    for g in C.GROUP_ORDER:
        s = haz_calls[haz_calls['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: hazard supports CV call "
              f"{int(s['hazard_supports'].sum())}/{len(s)}; "
              f"cue_off reactive-shaped {int(s['cueoff_reactive'].sum())}/{len(s)}")

    # 1c weber
    web = weber_readout(filt, cv_calls)
    print("\n=== 1c Weber (within CV-winning anchor, across-session SD~mean) ===")
    wm = web.merge(cv_calls[['mouse', 'group']], on='mouse')
    for g in C.GROUP_ORDER:
        s = wm[wm['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: mean k={s['weber_k'].mean():.3f}, "
              f"mean c={s['weber_c'].mean():.3f}, "
              f"mean |rho|={s['weber_cvtrend_rho'].abs().mean():.3f}, "
              f"scalar {int(s['weber_scalar'].sum())}/{len(s)}")

    # merge -> agreement matrix
    merged = (cv_calls.merge(haz_calls[['mouse', 'hazard_pi_win', 'hazard_pi_cueoff',
                                        'hazard_supports', 'cueoff_edge_ratio',
                                        'cueoff_reactive']], on='mouse', how='left')
              .merge(web, on='mouse', how='left'))
    out = os.path.join(A.RESULTS_DIR, 'anchor_id_per_mouse.csv')
    merged.to_csv(out, index=False)
    print(f"\nSaved {out}")
    conv = merged['cv_strong'] & merged['hazard_supports'] & merged['weber_scalar']
    print(f"All-3-readouts converge (strong CV + hazard supports + Weber scalar): "
          f"{int(conv.sum())}/{len(merged)} mice")

    # falsifier: cue_off must be worst-CV per group
    worst = pm.groupby('group')[refs].mean().idxmax(axis=1).to_dict()
    print(f"FALSIFIER cue_off-worst check: worst-CV anchor per group = {worst} "
          f"-> {'PASS' if all(v == 'cue_off' for v in worst.values()) else 'CHECK'}")

    plot_cv_heatmap(pm, cv_calls, refs)
    plot_group_hazards(haz_calls, curves, refs)
    plot_agreement(merged, refs)


if __name__ == '__main__':
    main()
