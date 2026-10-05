"""Step 0 of SHORT_BEHAVIOR_TALK.md: inventory before plotting, plus the recording-session cache.

    python analysis/short_only/sb0_inventory.py extract   # pickles -> rec_trials.csv, rec_licks.csv
    python analysis/short_only/sb0_inventory.py [report]  # print the inventory

Checks
  1  Short cohort: 14 mice, sessions per mouse, early / late third counts.
  2  Recording sessions (26 per-unit / 16 decoder mouse-days): which are in trials_cleaned, and
     which recording mice are among the 14.
  3  Lick times: behavior cohort = events_processed_<dir>.csv per session; recording sessions =
     the pickles' lick_bg / lick_wait / lick_cons events (cached here).
  4  GLM-HMM k=3 labels (trial_modes_k3_alltrials.csv, the file trial_type_labels.py and
     therefore pt2c / pt4c read): coverage, and mode index -> name.
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import so_common as C

warnings.filterwarnings('ignore', category=DeprecationWarning)

TRIAL_COLS = ['trial_id', 'event_start_time', 'event_end_time', 'missed', 'rewarded',
              'cue_on_time', 'cue_off_time', 'decision_time', 'background_length',
              'num_bg_repeat', 'good', 'consumption_length', 'last_lick_time']
LICK_TYPES = ('lick_bg', 'lick_wait', 'lick_cons')


def extract():
    """Per-trial behavior and every lick of the 26 recording sessions, from the pickles."""
    trows, lrows = [], []
    for sid in C.rec_session_ids():
        with open(os.path.join(C.PICKLE_DIR, sid + '.pkl'), 'rb') as f:
            d = pickle.load(f)
        tr, ev = d['trials'], d['events']
        t = tr[TRIAL_COLS].copy()
        t.insert(0, 'session_id', sid)
        t.insert(1, 'mouse', sid.split('_')[0])
        t.insert(2, 'date', sid.split('_')[1])
        t['missed'] = t['missed'].astype(bool)
        t['rewarded'] = t['rewarded'].astype(bool).astype(int)
        t['wait'] = t['decision_time'].astype(float) - t['cue_off_time'].astype(float)
        trows.append(t)
        lk = ev[ev['event_type'].isin(LICK_TYPES)][['trial_id', 'event_type', 'event_start_time',
                                                    'event_start_trial_time']].copy()
        lk.insert(0, 'session_id', sid)
        lrows.append(lk)
    T = pd.concat(trows, ignore_index=True)
    L = pd.concat(lrows, ignore_index=True)
    T.to_csv(C.REC_TRIALS_CSV, index=False)
    L.to_csv(C.REC_LICKS_CSV, index=False)
    print(f'  -> {C.REC_TRIALS_CSV}  ({len(T):,} trials, {T.session_id.nunique()} sessions, '
          f'{T.mouse.nunique()} mice)')
    print(f'  -> {C.REC_LICKS_CSV}  ({len(L):,} licks)')


def report():
    print('=' * 78)
    print('0.1  Short cohort (trials_cleaned.csv, group s)')
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'date', 'session_trial_num',
                             'miss_trial'], verbose=False)
    t = C.tag_thirds(t)
    g = t.groupby('mouse').agg(sessions=('dir', 'nunique'), trials=('dir', 'size'),
                               first=('date', 'min'), last=('date', 'max'))
    ph = t.drop_duplicates('dir').groupby(['mouse', 'phase']).size().unstack()
    g = g.join(ph)
    print(g.to_string())
    print(f'  {t.mouse.nunique()} mice, {t.dir.nunique()} sessions, {len(t):,} trials; '
          f'sessions/mouse {g.sessions.min()}-{g.sessions.max()} (median {g.sessions.median():.0f})')

    print('\n0.2  Recording sessions vs the behavior cohort')
    rec = C.rec_session_ids()
    dec = C.decoder_session_ids()
    print(f'  per-unit set: {len(rec)} sessions / {len({s.split("_")[0] for s in rec})} mice; '
          f'decoder set: {len(dec)} sessions / {len({s.split("_")[0] for s in dec})} mice; '
          f'decoder subset of per-unit: {set(dec) <= set(rec)}')
    days = t.drop_duplicates('dir')[['mouse', 'date', 'dir', 'session']]
    cohort = set(t.mouse.unique())
    n_in = 0
    for sid in rec:
        m, dt = sid.split('_')[:2]
        hit = days[(days.mouse == m) & (days.date == dt)]
        n_in += len(hit) > 0
        tag = (f"IN trials_cleaned ({hit.dir.iloc[0]}, session {hit.session.iloc[0]})"
               if len(hit) else ('mouse not in cohort' if m not in cohort
                                 else 'not in trials_cleaned'))
        print(f'    {sid:<22} {"D" if sid in dec else " "}  {tag}')
    rec_mice = sorted({s.split('_')[0] for s in rec})
    print(f'  {n_in}/{len(rec)} recording sessions are in trials_cleaned')
    print(f'  recording mice in the 14: {[m for m in rec_mice if m in cohort]} '
          f'({sum(m in cohort for m in rec_mice)}/{len(rec_mice)}); '
          f'not: {[m for m in rec_mice if m not in cohort]}')
    print('  -> recording-session behavior is read from the neural pickles (rec_trials.csv)')

    print('\n0.3  Lick times')
    ex = t.dir.iloc[0]
    p = os.path.join(C.DATA_FOLDER, ex, f'events_processed_{ex}.csv')
    print(f'  behavior cohort: {C.DATA_FOLDER}/<dir>/events_processed_<dir>.csv '
          f'(key == "lick", value == 1; state in_background / in_wait / in_consumption); '
          f'example exists: {os.path.exists(p)}')
    n_ev = sum(os.path.exists(os.path.join(C.DATA_FOLDER, d, f'events_processed_{d}.csv'))
               for d in t.dir.unique())
    print(f'  events files present for {n_ev}/{t.dir.nunique()} cohort sessions')
    if os.path.exists(C.REC_LICKS_CSV):
        L = C.load_rec_licks()
        print(f'  recording sessions: {C.REC_LICKS_CSV}: {len(L):,} licks, '
              f'{L.session_id.nunique()} sessions; types {L.event_type.value_counts().to_dict()}')
    else:
        print('  recording sessions: run `extract` first')

    print('\n0.4  GLM-HMM k=3 state labels')
    lab = pd.read_csv(C.LABEL_CSV_K3, usecols=['mouse', 'group', 'dir'])
    lab = lab[lab.mouse.isin(cohort)]
    ld = set(lab.dir.unique())
    cd = set(t.dir.unique())
    print(f'  file: {C.LABEL_CSV_K3}')
    print(f'  (read by cheerios trial_type_labels.py -> state_soft_trials.csv -> pt2c / pt4c)')
    print(f'  Short mice labeled: {lab.mouse.nunique()}; labeled sessions {len(ld)}; '
          f'cohort sessions covered {len(cd & ld)}/{len(cd)}; extra labeled sessions '
          f'(not in trials_cleaned) {len(ld - cd)}')
    lab_days = {(d.split('_')[-1], d[:10]) for d in ld}
    cov = [s for s in rec if tuple(s.split('_')[:2]) in lab_days]
    print(f'  recording sessions with labels: {len(cov)}/{len(rec)}; decoder sessions with '
          f'labels: {sum(s in cov for s in dec)}/{len(dec)} '
          f'(missing: {[s for s in dec if s not in cov]})')
    print('  mode -> name (cheerios q12 / pt2c, final 2026-09-29; label = argmax posterior):')
    print('    0 = reactive  (file column p_reactive; behavior_summary_v2 "cue-aiming")')
    print('    1 = engaged   (file column p_engaged)')
    print('    2 = satiated  (file column p_timed -- the file\'s fit-order name is wrong)')
    print('=' * 78)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'report'
    if mode == 'extract':
        extract()
    report()
