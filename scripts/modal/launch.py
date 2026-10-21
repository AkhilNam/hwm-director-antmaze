"""Submit, track and fetch unified-repo jobs on Modal under a hard spending cap.

Every job reserves hours x rate before it is spawned; a job that would push the
total past the cap is refused. The per-call timeout equals the reserved hours,
so a job cannot run longer than it paid for. When a job finishes, its
reservation shrinks to the measured runtime.

    python scripts/modal/launch.py train --hours 6 umaze_gpu_s0 -- --seed 0 --steps 1000000
    python scripts/modal/launch.py eval --hours 1 umaze_gpu_s0/last.pt -- --episodes 100
    python scripts/modal/launch.py module --hours 1 worker_overfit -- /vol/runs/x/step_0100000.pt --out /vol/runs/x/overfit.json
    python scripts/modal/launch.py status
    python scripts/modal/launch.py fetch umaze_gpu_s0          # logs and metrics, never checkpoints
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('MODAL_CONFIG_PATH', str(Path.home() / '.hwm-modal-client' / 'modal-auth.toml'))
import modal  # noqa: E402

HERE = Path(__file__).resolve().parent
LEDGER = HERE / 'ledger.json'
REPO = HERE.parents[1]
# Conservative L40S + 4 CPU + 16 GiB estimate in USD/hour (Modal list prices are a bit lower).
DEFAULT = {'cap_usd': 100.0, 'rate_usd_per_hour': 2.6, 'jobs': []}


def load():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else dict(DEFAULT)


def save(ledger):
    LEDGER.write_text(json.dumps(ledger, indent=2))


def reserved(ledger):
    return sum(j['reserved_usd'] for j in ledger['jobs'])


def refresh(ledger):
    """Mark finished jobs and shrink their reservation to the measured runtime."""
    for job in ledger['jobs']:
        if job['state'] != 'submitted':
            continue
        call = modal.FunctionCall.from_id(job['call_id'])
        try:
            result = call.get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError):
            continue  # Still running.
        except Exception as exc:  # The job failed or was cancelled; keep its full reservation.
            job['state'], job['error'] = 'failed', repr(exc)[:300]
            continue
        job['state'], job['result'] = 'finished', result
        seconds = result.get('seconds') if isinstance(result, dict) else None
        if seconds:
            job['reserved_usd'] = round(min(job['reserved_usd'], seconds / 3600 * ledger['rate_usd_per_hour']), 4)


def submit(kind, target, hours, args):
    # An argument with spaces means a shell passed several options as one word (zsh does this).
    bad = [a for a in args if ' ' in a]
    if bad:
        sys.exit(f'refused: argument(s) contain spaces, check shell word-splitting: {bad}')
    ledger = load()
    refresh(ledger)
    cost = round(hours * ledger['rate_usd_per_hour'], 4)
    total = reserved(ledger)
    if total + cost > ledger['cap_usd']:
        sys.exit(f'refused: ${total:.2f} reserved + ${cost:.2f} would exceed the ${ledger["cap_usd"]:.0f} cap')
    if kind in ('train', 'hiql', 'ogbench_main', 'train_d4rl', 'hiql_d4rl') and any(j['target'] == target and j['state'] == 'submitted' for j in ledger['jobs']):
        sys.exit(f'refused: a train job for {target} is still running')
    fn = modal.Function.from_name('hwm-unified', kind).with_options(timeout=int(hours * 3600))
    call = fn.spawn(target, args)
    ledger['jobs'].append({
        'kind': kind, 'target': target, 'args': args, 'hours': hours, 'reserved_usd': cost,
        'call_id': call.object_id, 'state': 'submitted',
        'submitted_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    })
    save(ledger)
    print(f'{kind} {target}: call {call.object_id}, reserved ${cost:.2f}; total ${total + cost:.2f} of ${ledger["cap_usd"]:.0f}')


def status():
    ledger = load()
    refresh(ledger)
    save(ledger)
    for j in ledger['jobs']:
        print(f"{j['submitted_utc']}  {j['kind']:5} {j['target']:32} {j['state']:9} ${j['reserved_usd']:.2f}  {j['call_id']}")
    print(f"reserved ${reserved(ledger):.2f} of ${ledger['cap_usd']:.0f} cap")


def fetch(run):
    vol = modal.Volume.from_name('hwm-unified-runs')
    out = REPO / 'runs' / run
    out.mkdir(parents=True, exist_ok=True)
    for entry in vol.listdir(f'runs/{run}'):
        name = Path(entry.path).name
        if name.endswith('.pt') or entry.type != modal.volume.FileEntryType.FILE:
            continue
        with open(out / name, 'wb') as f:
            for chunk in vol.read_file(entry.path):
                f.write(chunk)
    print(f'fetched runs/{run} (without checkpoints) into {out}')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for kind in ('train', 'eval', 'module', 'hiql', 'ogbench', 'train_d4rl', 'module_d4rl', 'hiql_d4rl', 'gpu_d4rl'):
        s = sub.add_parser(kind)
        s.add_argument('target')
        s.add_argument('--hours', type=float, required=True)
        s.add_argument('args', nargs=argparse.REMAINDER)
    sub.add_parser('status')
    sub.add_parser('fetch').add_argument('run')
    a = p.parse_args()
    if a.cmd in ('train', 'eval', 'module', 'hiql', 'ogbench', 'train_d4rl', 'module_d4rl', 'hiql_d4rl', 'gpu_d4rl'):
        args = a.args[1:] if a.args[:1] == ['--'] else a.args
        submit({'train': 'train', 'eval': 'evaluate', 'module': 'module', 'hiql': 'hiql', 'ogbench': 'ogbench_main', 'train_d4rl': 'train_d4rl', 'module_d4rl': 'module_d4rl', 'hiql_d4rl': 'hiql_d4rl', 'gpu_d4rl': 'gpu_module_d4rl'}[a.cmd], a.target, a.hours, args)
    elif a.cmd == 'status':
        status()
    else:
        fetch(a.run)


if __name__ == '__main__':
    main()
