"""Figure 1 — Group difference in wait time (Short vs Long BG).

Key Figure-1 claim: the Short and Long groups wait significantly different amounts
even though the reward function is identical (only the background differs), in the
direction the global reward rate predicts. This is the result that motivates Figure 2
(mice adapt wait time to background context).

Design (between-subjects: 15 Short vs 18 Long mice -> the *mouse* is the unit of
evidence, never the trial/session, per brief §0.1). One 3-panel figure:

  a (the claim):   per-mouse mean wait on each mouse's LATE sessions (last 1/3), raincloud
      (half-violin of the per-mouse values + box + mouse dots), Mann-Whitney star.
  b (robustness):  the same per-mouse mean wait in each fifth of every mouse's own training
      (STAGES equal parts of its sessions), one faint line per mouse + mean ± SEM across mice,
      Mann-Whitney star per stage. Splitting each mouse's own sessions keeps every mouse in
      every point; a per-session-index curve loses mice as they finish training (all 33 through
      ~session 22, 8 Long / 6 Short past 60), so its late part shows WHICH mice remain.
  c (the cause):   per-mouse global reward rate on the late sessions (session reward volume /
      session time, in rewards/min), raincloud as in a, Mann-Whitney star: the Long background
      makes the environment ~1.8x poorer.
The rate -> wait link (keep waiting while the marginal gain p'(t)*R beats the global rate, MVT)
is told on the slide, not drawn; crossing_time() prints that prediction for the measured rates.

Wait = completed trials only (misses excluded, see _hits). Statistics are per mouse; the
trial-level LMEM in 7_LMEM.ipynb corroborates the group effect controlling for session.

Run:  python analysis/fig1/group_difference.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as C

STAGES = 5                               # panel b: each mouse's sessions in this many parts
TO_PER_MIN = 60.0 / C.REWARD_VOLUME      # ul/s -> rewards/min (sessions `rewards` is volume, ul)


def _hits(trials):
    """Completed trials only. Since 2026-11-16 the group-difference wait excludes misses: the
    rate objective predicts the arithmetic mean of the waits the mouse made, and a miss is a
    disengagement capped at the 60 s timeout, not a 60 s wait (it adds ~0.8 s to the Long-Short
    gap). With misses at 60 s the late-third numbers were 2.13 / 4.44 s (31 mice)."""
    return trials.loc[~trials['miss_trial'].astype(bool)]


def per_mouse_means(trials):
    """Per-mouse mean wait over the given sessions (completed trials, misses excluded)."""
    return (_hits(trials).groupby(['group', 'mouse'])['time_waited']
            .mean().reset_index(name='mean_wait'))


def per_mouse_reward_rate(trials_late, sessions):
    """Per-mouse global reward rate over the same late sessions, in rewards/min:
    sum of session reward volume / sum of session time (stitch breaks excluded upstream)."""
    keep = trials_late[['mouse', 'session']].drop_duplicates()
    s = sessions.merge(keep, on=['mouse', 'session'])
    r = s.groupby(['group', 'mouse']).agg(rew=('rewards', 'sum'), t=('session_time', 'sum'))
    return (r['rew'] / r['t'] * TO_PER_MIN).reset_index(name='reward_rate')


def per_mouse_stage_waits(trials, n_stages=STAGES):
    """Per mouse x training stage: mean wait (completed trials) where stage k holds the k-th of
    `n_stages` equal parts of that mouse's own sessions (in session order)."""
    rows = []
    for (g, mo), d in trials.groupby(['group', 'mouse']):
        ses = np.sort(d['session'].unique())
        stage = {s: min(int(i * n_stages / len(ses)), n_stages - 1) for i, s in enumerate(ses)}
        h = _hits(d)
        w = h.groupby(h['session'].map(stage))['time_waited'].mean()
        rows += [{'group': g, 'mouse': mo, 'stage': int(k), 'mean_wait': v} for k, v in w.items()]
    return pd.DataFrame(rows)


def _mw(df, col):
    s = df.loc[df['group'] == 's', col].values
    l = df.loc[df['group'] == 'l', col].values
    u, p = stats.mannwhitneyu(s, l, alternative='two-sided')
    return s, l, u, p


def group_stats(pm, label='all sessions'):
    """Per-mouse Mann-Whitney U + Welch t-test on the two groups' mean waits."""
    s, l, u, p_mw = _mw(pm, 'mean_wait')
    t, p_t = stats.ttest_ind(s, l, equal_var=False)
    rec = {
        'window': label,
        'n_short': len(s), 'n_long': len(l),
        'mean_short': s.mean(), 'sem_short': C.sem(s),
        'mean_long': l.mean(), 'sem_long': C.sem(l),
        'mannwhitney_U': u, 'mannwhitney_p': p_mw,
        'welch_t': t, 'welch_p': p_t,
    }
    print(f"\n=== Group difference in wait (per-mouse means, {label}) ===")
    print(f"  Short: {rec['mean_short']:.2f} ± {rec['sem_short']:.2f} s (n={len(s)})")
    print(f"  Long : {rec['mean_long']:.2f} ± {rec['sem_long']:.2f} s (n={len(l)})")
    print(f"  Mann-Whitney U={u:.0f}, p={p_mw:.3g} ({C.stars(p_mw)})")
    print(f"  Welch t={t:.2f}, p={p_t:.3g} ({C.stars(p_t)})")
    return rec


def rate_stats(rr):
    s, l, u, p = _mw(rr, 'reward_rate')
    print("\n=== Global reward rate (per mouse, late sessions, rewards/min) ===")
    print(f"  Short: {s.mean():.2f} ± {C.sem(s):.2f} (n={len(s)})   Long: {l.mean():.2f} ± "
          f"{C.sem(l):.2f} (n={len(l)})   ratio {s.mean() / l.mean():.2f}x")
    print(f"  Mann-Whitney U={u:.0f}, p={p:.3g} ({C.stars(p)})")
    return {'n_short': len(s), 'n_long': len(l), 'mean_short': s.mean(), 'sem_short': C.sem(s),
            'mean_long': l.mean(), 'sem_long': C.sem(l), 'mannwhitney_U': u, 'mannwhitney_p': p}


def stage_stats(ps):
    rows = []
    print(f"\n=== Wait by training stage (each mouse's sessions in {STAGES}; per-mouse means) ===")
    for k, d in ps.groupby('stage'):
        s, l, u, p = _mw(d, 'mean_wait')
        rows.append({'stage': k, 'n_short': len(s), 'n_long': len(l),
                     'mean_short': s.mean(), 'sem_short': C.sem(s),
                     'mean_long': l.mean(), 'sem_long': C.sem(l),
                     'mannwhitney_U': u, 'mannwhitney_p': p})
        print(f"  stage {k + 1}: Short {s.mean():.2f} ± {C.sem(s):.2f}  Long {l.mean():.2f} ± "
              f"{C.sem(l):.2f}  (n={len(s)}/{len(l)})  Mann-Whitney p={p:.2g} ({C.stars(p)})")
    return pd.DataFrame(rows)


def crossing_time(rate_per_min):
    """Wait at which the marginal gain p'(t)*R falls to `rate_per_min` (rewards/min)."""
    return 3.0 * np.log(0.9 / 3.0 * C.REWARD_VOLUME * TO_PER_MIN / rate_per_min)


# =============================================================================
# Panels
# =============================================================================

def _raincloud_panel(ax, df, col, p, ylabel, title, rng):
    """Per-mouse values per group as a raincloud: half-violin (KDE of the per-mouse values,
    cut at the data range) left of the position, a narrow box on it, jittered mouse dots to the
    right; Mann-Whitney star."""
    ymax = df[col].max()
    for i, g in enumerate(C.GROUP_ORDER):
        v = df.loc[df['group'] == g, col].values
        grid = np.linspace(v.min(), v.max(), 200)
        dens = stats.gaussian_kde(v)(grid)
        dens = dens / dens.max() * 0.32
        ax.fill_betweenx(grid, i - 0.08 - dens, i - 0.08, color=C.PALETTE[g], alpha=0.45, lw=0)
        ax.plot(i - 0.08 - dens, grid, color=C.PALETTE[g], lw=1.2)
        bp = ax.boxplot([v], positions=[i], widths=0.07, patch_artist=True, showfliers=False,
                        showcaps=False, zorder=3)
        bp['boxes'][0].set_facecolor('white')
        bp['medians'][0].set_color('k')
        ax.scatter(i + 0.14 + rng.uniform(-0.05, 0.05, len(v)), v, s=28, color=C.PALETTE[g],
                   edgecolor='k', linewidth=0.4, alpha=0.9, zorder=3)
    yb = ymax * 1.08
    ax.plot([0, 1], [yb, yb], 'k-', lw=1)
    ax.text(0.5, yb, C.stars(p), ha='center', va='bottom', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_xlim(-0.6, 1.4)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax * 1.20)
    ax.set_title(title, fontsize=11)


def experienced_bg(trials_late):
    """Per mouse: mean realized background (bg_length, cue on to cue off, restarts included),
    late sessions, stall trials dropped. Returns a Series indexed by (group, mouse)."""
    bg = C.drop_stall_trials(C.TRIALS_PATH, ['mouse', 'group', 'session', 'bg_length'])
    keys = trials_late[['mouse', 'session']].drop_duplicates()
    bg = bg.merge(keys, on=['mouse', 'session'])
    per_mouse = bg.groupby(['group', 'mouse'])['bg_length'].mean()
    for g in C.GROUP_ORDER:
        print(f"  [rate curve] {C.GROUP_LABELS[g]}: experienced background "
              f"{per_mouse.loc[g].mean():.2f} s (drawn {C.BG_MEAN_S[g]:.0f} s), "
              f"{per_mouse.loc[g].min():.2f}-{per_mouse.loc[g].max():.2f} s across mice")
    return per_mouse


def _tint(color, f):
    r, g, b = matplotlib.colors.to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def _rate_curve_panel(ax, pm, bg_mouse):
    """Reward rate vs wait, one thin curve per mouse at its own EXPERIENCED background (mean
    realized background, restarts included; bt4 a/b style), and an open circle where the
    mouse's late mean wait sits on its own curve. The top of the curve is flat, so the waits
    sit near it."""
    t = np.linspace(0.01, 12, 600)
    y_label_top = 0.0
    for g in C.GROUP_ORDER:
        col = C.PALETTE[g]
        for m, w in pm.loc[pm['group'] == g, ['mouse', 'mean_wait']].itertuples(index=False):
            tbg = bg_mouse.loc[(g, m)]
            ax.plot(t, C.reward_rate(t, tbg), color=_tint(col, 0.35), lw=0.8, zorder=1)
            ax.plot(w, C.reward_rate(w, tbg), 'o', ms=6, mfc='white', mec=col, mew=1.2,
                    zorder=3)
        # peak: mean over mice of each mouse's own optimum, marked above its highest curve
        peaks = [C.optimal_wait(tb) for tb in bg_mouse.loc[g].values]
        t_opt = float(np.mean([p[0] for p in peaks]))
        y_top = float(np.max([p[1] for p in peaks]))
        ax.plot(t_opt, y_top + 0.012, 'v', ms=7, color=col, mec='k', mew=0.5, zorder=4)
        ax.text(t_opt, y_top + 0.022, f'{t_opt:.1f} s', ha='center', va='bottom', fontsize=9)
        y_label_top = max(y_label_top, y_top + 0.06)
        print(f"  [rate curve] {C.GROUP_LABELS[g]}: peak at {t_opt:.2f} s "
              f"({min(p[0] for p in peaks):.2f}-{max(p[0] for p in peaks):.2f} s across mice)")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, y_label_top)
    ax.set_xlabel('Wait (s)')
    ax.set_ylabel('Reward rate (µl/s)')
    ax.set_title('Reward rate by wait', fontsize=11)


def _stage_panel(ax, ps, st):
    """Per-mouse wait in each training stage: mean ± SEM across mice (shaded), Mann-Whitney
    star per stage."""
    top = 0.0
    for g in C.GROUP_ORDER:
        a = ps[ps['group'] == g].groupby('stage')['mean_wait'].agg(['mean', C.sem])
        ax.fill_between(a.index, a['mean'] - a['sem'], a['mean'] + a['sem'],
                        color=C.PALETTE[g], alpha=0.25, lw=0, zorder=1)
        ax.plot(a.index, a['mean'], color=C.PALETTE[g], marker=C.MARKERS[g], ms=7, lw=2,
                mec='k', mew=0.6, zorder=2)
        top = max(top, (a['mean'] + a['sem']).max())
    for _, r in st.iterrows():
        ax.text(r['stage'], top * 1.08, C.stars(r['mannwhitney_p']), ha='center', va='bottom',
                fontsize=11)
    ax.set_ylim(0, top * 1.25)
    ax.set_xticks(range(STAGES))
    ax.set_xticklabels(['early'] + [''] * (STAGES - 2) + ['late'])
    ax.set_xlim(-0.5, STAGES - 0.5)
    ax.set_xlabel(f"Training stage (fifths of each mouse's sessions)")
    ax.set_ylabel('Mean wait per mouse (s)')
    ax.set_title('Wait over training', fontsize=11)


def plot(pm_late, rec_late, rr, rec_rate, ps, st, out_name, bg_mouse):
    # 2026-11-17 (Rebekah): panel c is the reward-rate curve (tt1 b style, experienced
    # background) instead of the global-reward-rate raincloud; the rate stats are still computed
    # and saved by main() (group_reward_rate_*.csv).
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6),
                             gridspec_kw={'width_ratios': [1, 1.4, 1.3]})
    rng = np.random.default_rng(C.RANDOM_SEED)
    _raincloud_panel(axes[0], pm_late, 'mean_wait', rec_late['mannwhitney_p'],
                     'Mean wait per mouse (s)', 'Wait (late sessions)', rng)
    _stage_panel(axes[1], ps, st)
    _rate_curve_panel(axes[2], pm_late, bg_mouse)
    for ax, letter in zip(axes, 'abc'):
        ax.text(-0.18, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, out_name)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    trials = C.load_trials()
    trials_late = C.late_sessions(trials)

    pm_late = per_mouse_means(trials_late)
    pm_late.to_csv(os.path.join(C.RESULTS_DIR, 'group_wait_per_mouse_late.csv'), index=False)
    rec_late = group_stats(pm_late, 'late sessions (last 1/3)')
    rec_all = group_stats(per_mouse_means(trials), 'all sessions')   # reported for reference

    rr = per_mouse_reward_rate(trials_late, C.load_sessions())
    rec_rate = rate_stats(rr)
    for g in C.GROUP_ORDER:   # the MVT prediction told on the slide (not drawn)
        rho = rr.loc[rr['group'] == g, 'reward_rate'].mean()
        print(f"  [MVT] {C.GROUP_LABELS[g]}: global rate {rho:.2f} rewards/min -> marginal gain "
              f"of waiting falls to it at {crossing_time(rho):.2f} s")
    ps = per_mouse_stage_waits(trials)
    st = stage_stats(ps)

    plot(pm_late, rec_late, rr, rec_rate, ps, st, 'group_wait_difference.png',
         experienced_bg(trials_late))

    pd.DataFrame([rec_late, rec_all]).to_csv(
        os.path.join(C.RESULTS_DIR, 'group_wait_stats.csv'), index=False)
    rr.to_csv(os.path.join(C.RESULTS_DIR, 'group_reward_rate_per_mouse_late.csv'), index=False)
    pd.DataFrame([rec_rate]).to_csv(
        os.path.join(C.RESULTS_DIR, 'group_reward_rate_stats.csv'), index=False)
    ps.to_csv(os.path.join(C.RESULTS_DIR, 'group_wait_per_mouse_stage.csv'), index=False)
    st.to_csv(os.path.join(C.RESULTS_DIR, 'group_wait_stage_stats.csv'), index=False)


if __name__ == '__main__':
    main()
