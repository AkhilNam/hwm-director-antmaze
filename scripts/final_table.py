"""Aggregate full_eval JSONs into one Section 9.5 table (mean ± std over seeds).

    python scripts/final_table.py runs umaze_hgoal_high medium_hgoal_high ...
    PREFIX=final_r python scripts/final_table.py runs d4rl_umaze_out_high ...   (reads final_r{1,25}.json)
"""
import glob
import json
import os
import sys

import numpy as np

root, groups = sys.argv[1], sys.argv[2:]
fmt = lambda v, pct=False: '-' if not v else (f'{100*np.mean(v):.0f}±{100*np.std(v):.0f}%' if pct else f'{np.mean(v):.2f}±{np.std(v):.2f}')

for g in groups:
    for rp in (1, 25):
        files = sorted(glob.glob(f'{root}/{g}_s[0-9]/{os.environ.get("PREFIX", "full_eval_r")}{rp}.json'))
        if not files:
            continue
        runs = [json.load(open(f)) for f in files]
        print(f'\n### {g} — replan every {rp} step(s) — {len(runs)} seeds × {runs[0].get("K")}-step subgoals, layout {runs[0]["layout"]}')
        print('| Metric | Director | HWM |\n|---|---|---|')
        col = lambda m, k: [r[m][k] for r in runs if r[m].get(k) is not None]
        rows = [('Success rate', 'success_rate', True), ('Path efficiency (median)', 'path_efficiency_median', False),
                ('Subgoal validity (in data support)', 'subgoal_validity', True),
                ('Subgoal reached within K', 'subgoal_reached_in_episode', True),
                ('Near-goal handoff share', 'handoff_frac', True),
                ('ms per high-level decision', 'ms_per_decision', False)]
        for label, k, pct in rows:
            print(f'| {label} | {fmt(col("director", k), pct)} | {fmt(col("hwm", k), pct)} |')
        for band in ('low', 'mid', 'high'):
            d = [r['director']['ood_success_by_coverage'][band] for r in runs if r['director']['ood_success_by_coverage'][band] is not None]
            h = [r['hwm']['ood_success_by_coverage'][band] for r in runs if r['hwm']['ood_success_by_coverage'][band] is not None]
            print(f'| OOD success, {band}-coverage starts | {fmt(d, True)} | {fmt(h, True)} |')
        for m_idx in (0, 3, 7):
            d = [r['prediction_error']['director']['median_m'][m_idx] for r in runs]
            h = [r['prediction_error']['hwm']['median_m'][m_idx] for r in runs]
            print(f'| Prediction error, median, {m_idx + 1} high steps ahead (m) | {fmt(d)} | {fmt(h)} |')
        p = runs[0]['parameters']
        print(f'| High-level parameters | {p["director_high"]/1e6:.2f}M | {p["hwm_high"]/1e6:.2f}M |')
        w = [r['worker_reach_heldout'] for r in runs]
        print(f'| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | '
              f'{fmt([x["reached"] for x in w], True)} / {fmt([x.get("reached_anytime_K") for x in w if x.get("reached_anytime_K") is not None], True)} / '
              f'{fmt([x.get("reached_within_2K") for x in w if x.get("reached_within_2K") is not None], True)} | (shared) |')
