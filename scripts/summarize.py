"""Print a Director vs HWM table from every run's eval.jsonl (and eval_ckpt outputs).

    python scripts/summarize.py [runs]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs')
cols = ('success_rate', 'min_goal_distance', 'subgoal_reached', 'subgoal_stride_m')
print(f"{'run':28} {'source':22} {'step':>6} {'method':9} {'eps':>4} " + ' '.join(f'{c[:14]:>14}' for c in cols) + f" {'pred@8 (m)':>10}")
for run in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = []
    if (run / 'eval.jsonl').exists():
        rows += [('train-eval', json.loads(l)) for l in (run / 'eval.jsonl').read_text().splitlines()]
    rows += [(f.stem, json.loads(f.read_text())) for f in sorted(run.glob('eval_step*.json'))]
    for source, r in rows:
        for m in ('director', 'hwm'):
            if m not in r:
                continue
            pred = r.get('prediction_error_m', {}).get(m)
            vals = ' '.join(f"{r[m].get(c):>14.3f}" if r[m].get(c) is not None else f"{'-':>14}" for c in cols)
            print(f"{run.name:28} {source:22} {r['step']:>6} {m:9} {r[m]['episodes']:>4} {vals} {pred[-1] if pred else float('nan'):>10.2f}")
