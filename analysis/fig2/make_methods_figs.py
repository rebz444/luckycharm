"""Methods-slide figures for the GLM-HMM talk:
  1. graphical_model.png   — the generative model (states, emissions, inputs).
  2. em_loop.png           — the EM training loop (E-step / M-step cycle).
  3. worked_example.png    — one mouse's ACTUAL fitted pi, A, and the two weight
                             vectors w_reactive / w_timed side by side.

Run:  python analysis/fig2/make_methods_figs.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import common as C
import task5_history_dependence as t5
import task6_glmhmm_modes as t6
from glmhmm import GaussianGLMHMM

EXAMPLE_MOUSE = 'RZ058'          # same mouse as the raster, for continuity
ANALYZED = os.path.join(C.DATA_FOLDER, 'trials_training_analyzed.csv')
ARR = dict(arrowstyle='-|>', lw=1.6, color='k', mutation_scale=16)


# =============================================================================
# 1. Graphical model
# =============================================================================

def draw_graphical_model():
    fig, ax = plt.subplots(figsize=(11, 5.2)); ax.axis('off')
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2)
    cols = [('t-1', 2.0), ('t', 5.5), ('t+1', 9.0)]
    zy, yy, xy = 4.0, 2.1, 0.5

    for lab, xc in cols:
        ax.add_patch(Circle((xc, zy), 0.46, fc='white', ec='k', lw=1.8, zorder=3))
        ax.text(xc, zy, f'$z_{{{lab}}}$', ha='center', va='center', fontsize=15)
        ax.add_patch(Circle((xc, yy), 0.46, fc='0.82', ec='k', lw=1.8, zorder=3))
        ax.text(xc, yy, f'$y_{{{lab}}}$', ha='center', va='center', fontsize=15)
        ax.add_patch(Rectangle((xc - 0.34, xy - 0.30), 0.68, 0.60, fc='0.96', ec='k', lw=1.2))
        ax.text(xc, xy, f'$x_{{{lab}}}$', ha='center', va='center', fontsize=11)
        ax.annotate('', (xc, yy + 0.46), (xc, zy - 0.46), arrowprops=ARR)      # z -> y
        ax.annotate('', (xc, yy - 0.46), (xc, xy + 0.30), arrowprops=ARR)      # x -> y

    # transitions z -> z
    ax.annotate('', (cols[1][1] - 0.46, zy), (cols[0][1] + 0.46, zy), arrowprops=ARR)
    ax.annotate('', (cols[2][1] - 0.46, zy), (cols[1][1] + 0.46, zy), arrowprops=ARR)
    ax.annotate('', (cols[0][1] - 0.46, zy), (0.6, zy), arrowprops=dict(**{**ARR, 'ls': '--'}))
    ax.annotate('', (10.4, zy), (cols[2][1] + 0.46, zy), arrowprops=dict(**{**ARR, 'ls': '--'}))

    # labels
    ax.text((cols[0][1] + cols[1][1]) / 2, zy + 0.28, r'$A_{jk}$  (transitions)',
            ha='center', fontsize=11, color='#b2480a')
    ax.text(cols[1][1] + 0.55, (zy + yy) / 2, r'$\mathbf{w}_k,\,\sigma_k$',
            ha='left', va='center', fontsize=12, color='#1f4e79')
    ax.text(0.6, zy + 0.35, r'$\pi$', ha='center', fontsize=13, color='#b2480a')

    ax.text(5.5, 4.95, 'Input-driven GLM-HMM (one mouse)', ha='center', fontsize=14, weight='bold')
    legend = ('$z_t$ : hidden mode (reactive / timed)        '
              '$y_t$ : behaviour = z-scored log(wait)        '
              '$x_t$ : 12 pre-decision inputs')
    ax.text(5.5, -0.05, legend, ha='center', fontsize=9.5, color='0.25')
    ax.text(5.5, 1.15, 'emission:  $y_t \\mid z_t{=}k \\sim \\mathcal{N}(\\mathbf{w}_k^\\top \\mathbf{x}_t + b_k,\\ \\sigma_k^2)$',
            ha='center', fontsize=11, color='#1f4e79')
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'methods_graphical_model.png')
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig); print(f"  saved {out}")


# =============================================================================
# 2. EM loop
# =============================================================================

def draw_em_loop():
    fig, ax = plt.subplots(figsize=(10, 5.2)); ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12',
                                    fc=fc, ec='k', lw=1.6))
        ax.text(x + w / 2, y + h - 0.32, title, ha='center', va='top', fontsize=12.5, weight='bold')
        ax.text(x + w / 2, y + h - 0.78, body, ha='center', va='top', fontsize=9.6)

    box(0.4, 2.5, 4.3, 2.2, 'E-step  (infer modes)',
        'forward–backward (log-space)\n'
        r'$\rightarrow\ \gamma_t(k)$ = P(mode $k$ at trial $t$)' '\n'
        r'$\rightarrow\ \xi_t(j,k)$ = expected transitions', '#eaf2fb')
    box(5.3, 2.5, 4.3, 2.2, 'M-step  (update params)',
        r'$\pi,\ A$ from $\gamma,\ \xi$ (counts)' '\n'
        'each mode’s GLM = weighted\nregression (weights $\\gamma_t(k)$)\n'
        r'Gaussian $\rightarrow$ weighted least squares', '#fdeee2')

    ax.annotate('', (5.3, 3.0), (4.7, 3.0), arrowprops=ARR)
    ax.annotate('', (4.7, 4.2), (5.3, 4.2), arrowprops=ARR)
    ax.text(5.0, 4.45, 'iterate', ha='center', fontsize=9.5, style='italic')

    box(2.9, 0.2, 4.2, 1.5, 'Init  →  converge  →  output',
        'init: sticky $A$, random level-spread\n'
        r'stop when $\Delta\log\mathcal{L}<$ tol;  $\times$ restarts, keep best' '\n'
        'output: Viterbi mode label + posteriors per trial', '#eef7ee')
    ax.annotate('', (4.0, 2.5), (4.0, 1.7), arrowprops=dict(**{**ARR, 'ls': '--'}))
    ax.annotate('', (6.0, 1.7), (6.0, 2.5), arrowprops=dict(**{**ARR, 'ls': '--'}))

    ax.text(5.0, 5.0, 'EM training loop (per mouse)', ha='center', fontsize=14, weight='bold')
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'methods_em_loop.png')
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig); print(f"  saved {out}")


# =============================================================================
# 3. Worked example — one mouse's fitted parameters
# =============================================================================

def fit_example():
    cols = ['mouse', 'group', 'dir', 'session', 'session_trial_num', 'block_num',
            'time_waited', 'reward', 'miss_trial', 'bg_length', 'bg_repeats',
            'num_bg_licks', 'num_consumption_lick', 'mean_bg_lick_phase']
    tr = pd.read_csv(ANALYZED, usecols=cols)
    tr = tr[tr['mouse'] == EXAMPLE_MOUSE].reset_index(drop=True)
    mdf, _ = t5.build_design(tr, seq_keys=t6.SEQ_KEYS)
    X = StandardScaler().fit_transform(mdf[t6.INPUTS].values)
    lw = mdf['log_wait'].values
    y = (lw - lw.mean()) / (lw.std() + 1e-8)
    seq = mdf.groupby(list(t6.SEQ_KEYS), sort=False).ngroup().values
    m = GaussianGLMHMM(K=2, seed=0, n_restarts=3, max_iter=100, tol=1e-4).fit(X, y, seq)
    _, vit = m.predict_states(X, y, seq)
    order = np.argsort([mdf['time_waited'].values[vit == k].mean() for k in range(2)])
    A = m.A_[np.ix_(order, order)]
    pi = m.pi_[order]
    coefs = m.coefs_[order]
    inter = m.intercepts_[order]
    sig = np.exp(m.log_sigmas_)[order]
    return A, pi, coefs, inter, sig, mdf['group'].iloc[0]


def draw_worked_example():
    A, pi, coefs, inter, sig, grp = fit_example()
    feats = ['intercept'] + t6.INPUTS
    W = np.column_stack([inter, coefs])           # (2, 13): rows reactive, timed

    fig = plt.figure(figsize=(13, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 1.1], wspace=0.3, hspace=0.5)

    # initial dist + sigmas (text)
    axt = fig.add_subplot(gs[0, 0]); axt.axis('off')
    axt.text(0, 0.95, f'Mouse {EXAMPLE_MOUSE}  ({C.GROUP_LABELS[grp]})', fontsize=12, weight='bold')
    axt.text(0, 0.62, r'initial dist  $\pi$', fontsize=11)
    axt.text(0.05, 0.40, f'reactive: {pi[0]:.2f}      timed: {pi[1]:.2f}', fontsize=11)
    axt.text(0, 0.12, f'emission noise  $\\sigma$:   reactive {sig[0]:.2f}   timed {sig[1]:.2f}', fontsize=10)

    # transition matrix A heatmap
    axA = fig.add_subplot(gs[1, 0])
    im = axA.imshow(A, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            axA.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center',
                     color='white' if A[i, j] > 0.5 else 'k', fontsize=13)
    axA.set_xticks([0, 1]); axA.set_yticks([0, 1])
    axA.set_xticklabels(['→reactive', '→timed'], fontsize=9)
    axA.set_yticklabels(['reactive', 'timed'], fontsize=9)
    axA.set_title(r'transition matrix $A$', fontsize=11)
    dwell = [1 / (1 - A[k, k]) for k in range(2)]
    axA.set_xlabel(f'mean dwell:  reactive {dwell[0]:.0f},  timed {dwell[1]:.0f} trials', fontsize=9)

    # weight vectors side by side
    axW = fig.add_subplot(gs[:, 1])
    yy = np.arange(len(feats))[::-1]
    h = 0.38
    axW.barh(yy + h / 2, W[0], h, color='#e07b39', label='reactive')
    axW.barh(yy - h / 2, W[1], h, color='#3b6fb0', label='timed')
    axW.axvline(0, color='k', lw=1)
    axW.set_yticks(yy); axW.set_yticklabels(feats, fontsize=8.5)
    axW.set_xlabel('GLM weight  (effect on z-scored log-wait, per SD of input)', fontsize=9)
    axW.set_title(r'fitted weight vectors  $\mathbf{w}_{reactive}$  vs  $\mathbf{w}_{timed}$', fontsize=11)
    axW.legend(frameon=False, fontsize=10, loc='lower right')

    fig.suptitle('Worked example: one mouse’s actual fitted GLM-HMM parameters (K=2, logwait)',
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(C.FIG_DIR, 'methods_worked_example.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")
    # also dump the numbers as CSV for the slide table
    pd.DataFrame(W, index=['reactive', 'timed'], columns=feats).to_csv(
        os.path.join(C.RESULTS_DIR, f'methods_example_{EXAMPLE_MOUSE}_weights.csv'))
    print(f"  pi={np.round(pi,3)}  sigma={np.round(sig,3)}  A=\n{np.round(A,3)}")


def main():
    draw_graphical_model()
    draw_em_loop()
    draw_worked_example()


if __name__ == '__main__':
    main()
