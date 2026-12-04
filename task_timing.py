"""Task-program stalls, from the events files.

The Pi task program logs physical events (licks, visual cue on/off, pump) and its own state events
(trial, background, wait, consumption). Every program event answers a known trigger, and the reaction
normally takes ~3-12 ms (median; 99.9th pct 37-59 ms over all 1,566 exp2 sessions, measured
2026-11-16). Occasionally the program stalls for 0.1 s to seconds. Lick timestamps stay accurate
through a stall (lick -> consumption can take up to 3.9 s, impossible if the stalled loop stamped the
lick); the program's own events are what run late. So a stall inside a trial mis-measures that
trial's time_waited / bg_length (both are differences of program events) or delays its reward, and a
stall between trials lengthens the gap before the next cue on (normally decision + 3.000 s + ~30 ms).

Only numpy / pandas here, so analysis code anywhere can import it.
"""

import numpy as np
import pandas as pd

STALL_S = 0.1       # a program reaction slower than this is a stall (~2x the normal 99.9th pct)
RUN_BREAK_S = 60.0  # a handoff this long is the break between the two runs of a stitched session
T_CONSUMPTION = 3.0


def timing_lags(ev, t_c=T_CONSUMPTION):
    """Per-trial program stalls from one session's events (events_processed_<dir>.csv rows).

    Triggers -> program events checked:
        background 1  <- trial 1 or the lick that restarted it   cue on  <- background 1
        cue off       <- timer, last background 1 + time_bg      wait 1  <- cue off
        consumption 1 <- the decision lick                        trial 0 <- timer, consumption + t_c
    Returns one row per trial:
        lag_in_trial  slowest reaction between this trial's start and end (s)
        handoff       previous trial end -> this trial's first cue on (s; normally ~25-35 ms;
                      > RUN_BREAK_S at the break of a stitched session)
    """
    ev = ev.dropna(subset=['session_trial_num']).sort_values('session_time', kind='stable')
    k, v = ev['key'].values, ev['value'].values
    t = ev['session_time'].values.astype(float)
    tn = ev['session_trial_num'].values.astype(int)

    def at(key, val):
        m = (k == key) & (v == val)
        return t[m], tn[m], np.where(m)[0]

    def last_before(t_evt, t_trig):
        i = np.searchsorted(t_trig, t_evt, 'right') - 1
        out = np.full(len(t_evt), np.nan)
        ok = i >= 0
        out[ok] = t_trig[i[ok]]
        return out

    lick1 = at('lick', 1)[0]
    tr1, _, _ = at('trial', 1)
    tr0, tr0_n, _ = at('trial', 0)
    bg, bg_n, _ = at('background', 1)
    cue1, cue1_n, _ = at('visual', 1)
    cue0, cue0_n, cue0_i = at('visual', 0)
    wt, wt_n, _ = at('wait', 1)
    cons, cons_n, _ = at('consumption', 1)
    time_bg = pd.to_numeric(ev['time_bg'], errors='coerce').values
    rows = [
        (bg_n, bg - np.fmax(last_before(bg, tr1), last_before(bg, lick1))),
        (cue1_n, cue1 - last_before(cue1, bg)),
        (cue0_n, cue0 - (last_before(cue0, bg) + time_bg[cue0_i])),
        (wt_n, wt - last_before(wt, cue0)),
        (cons_n, cons - last_before(cons, lick1)),
    ]
    c_by_trial = pd.Series(cons, index=cons_n)
    c_by_trial = c_by_trial[~c_by_trial.index.duplicated()]
    has_c = np.isin(tr0_n, c_by_trial.index)            # misses end on the wait timer instead
    rows.append((tr0_n[has_c], tr0[has_c] - (c_by_trial.loc[tr0_n[has_c]].values + t_c)))
    lag = pd.concat([pd.Series(l, index=n) for n, l in rows])
    out = pd.DataFrame({'lag_in_trial': lag.groupby(level=0).max()})
    first_cue = pd.Series(cue1, index=cue1_n).groupby(level=0).min()
    prev_end = pd.Series(tr0, index=tr0_n + 1).groupby(level=0).max()
    out['handoff'] = (first_cue - prev_end).reindex(out.index)
    out.index.name = 'session_trial_num'
    return out.reset_index()


def stall_flags(ev):
    """timing_lags + the flags the trial table carries:
        stall      a stall inside the trial or in the handoff into it (incl. a run break):
                   drop the trial as an outcome, keep it as history for the next trial
        run_break  the first trial after the break of a stitched session"""
    out = timing_lags(ev)
    out['stall'] = (out['lag_in_trial'] > STALL_S) | (out['handoff'] > STALL_S)
    out['run_break'] = out['handoff'] > RUN_BREAK_S
    return out
