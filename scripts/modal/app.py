"""Standalone Modal app for the unified repo (separate from the older Codex controller).

Runs and the Minari dataset cache live on the Modal Volume `hwm-unified-runs`.
Spending is capped by scripts/modal/launch.py, which refuses jobs that would
push reserved cost past the cap. Deploy once with:

    modal deploy scripts/modal/app.py
"""
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

# The image is built from the local checkout; inside the container this file sits at /root/app.py.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else None
GPU = 'L40S'

image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install_from_requirements(str(REPO / 'requirements.txt') if REPO else 'requirements.txt')
    .pip_install('boto3')
    .env({'MINARI_DATASETS_PATH': '/vol/minari', 'PYTHONUNBUFFERED': '1', 'MUJOCO_GL': 'disable'})
    .add_local_python_source('hwm_unified')
)
volume = modal.Volume.from_name('hwm-unified-runs', create_if_missing=True)
app = modal.App('hwm-unified', image=image)


def _commit_every(seconds, stop):
    while not stop.wait(seconds):
        volume.commit()


@app.function(gpu=GPU, volumes={'/vol': volume}, timeout=24 * 3600, cpu=4.0, memory=16384)
def train(run_name: str, args: list[str]):
    """python -m hwm_unified.train --run-dir /vol/runs/<run_name> <args>, committing the volume every 5 min."""
    run_dir = f'/vol/runs/{run_name}'
    os.makedirs(run_dir, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    cmd = ['python', '-m', 'hwm_unified.train', '--run-dir', run_dir, *args]
    if os.path.exists(f'{run_dir}/last.pt'):
        cmd.append('--resume')
    t0 = time.time()
    with open(f'{run_dir}/stdout.log', 'a') as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    stop.set()
    Path(f'{run_dir}/MODAL_DONE.txt').write_text(f'exit={code} seconds={time.time() - t0:.0f}\n')
    volume.commit()
    return {'exit': code, 'seconds': time.time() - t0}


@app.function(gpu=GPU, volumes={'/vol': volume}, timeout=4 * 3600, cpu=4.0, memory=16384)
def evaluate(checkpoint: str, args: list[str]):
    """python -m hwm_unified.eval_ckpt /vol/runs/<checkpoint> <args>."""
    code = subprocess.call(['python', '-m', 'hwm_unified.eval_ckpt', f'/vol/runs/{checkpoint}', *args])
    volume.commit()
    return {'exit': code}


@app.function(volumes={'/vol': volume}, timeout=4 * 3600, cpu=4.0, memory=16384)
def module(name: str, args: list[str]):
    """CPU-only: python -m hwm_unified.<name> <args>, with /vol/runs paths."""
    t0 = time.time()
    code = subprocess.call(['python', '-m', f'hwm_unified.{name}', *args])
    volume.commit()
    # Reported as GPU-equivalent seconds scaled to CPU cost, so the launcher's ledger shrinks fairly.
    cpu_rate, gpu_rate = 4 * 0.0473 + 16 * 0.008, 2.6
    return {'exit': code, 'seconds': (time.time() - t0) * cpu_rate / gpu_rate, 'wall_seconds': time.time() - t0}


@app.function(volumes={'/vol': volume}, secrets=[modal.Secret.from_name('hwm-unified-aws')],
              schedule=modal.Period(hours=1), timeout=3600, cpu=1.0)
def sync_to_s3():
    """Hourly: copy new or changed files under /vol/runs to s3://$S3_BUCKET/modal-runs/ (checkpoints included)."""
    import boto3
    volume.reload()
    s3, bucket = boto3.client('s3'), os.environ['S3_BUCKET']
    existing = {}
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix='modal-runs/'):
        existing.update({o['Key']: o['Size'] for o in page.get('Contents', [])})
    uploaded = 0
    for root, _, names in os.walk('/vol/runs'):
        for name in names:
            path = os.path.join(root, name)
            key = 'modal-runs/' + os.path.relpath(path, '/vol/runs')
            if existing.get(key) != os.path.getsize(path):
                s3.upload_file(path, bucket, key)
                uploaded += 1
    print(f'uploaded {uploaded} files to s3://{bucket}/modal-runs/')
    return {'uploaded': uploaded}


# Official HIQL (OGBench, JAX) for validation, in its own image.
hiql_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('git')
    .pip_install('jax[cuda12]==0.4.38', 'flax==0.10.2', 'optax==0.2.4', 'distrax', 'ml_collections', 'chex',
                 'matplotlib', 'moviepy', 'wandb==0.17.9')
    .pip_install('torch', index_url='https://download.pytorch.org/whl/cpu')
    .pip_install('numpy', 'minari[hdf5,hf]==0.5.4', 'gymnasium==1.4.0', 'gymnasium-robotics==1.4.2', 'mujoco==3.1.6')
    .run_commands('git clone https://github.com/seohongpark/ogbench /ogbench', 'pip install -e /ogbench')
    # Logging only: force wandb offline-disabled (OGBench's main.py passes mode='online' explicitly).
    .run_commands('printf "%s\\n" "import wandb as _w" "_init = _w.init" '
                  '"_w.init = lambda *a, **k: _init(*a, **{**k, \\"mode\\": \\"disabled\\"})" '
                  '> "$(python -c \'import site; print(site.getsitepackages()[0])\')/sitecustomize.py"')
    .env({'MINARI_DATASETS_PATH': '/vol/minari', 'OGBENCH_DIR': '/ogbench', 'MUJOCO_GL': 'disable',
          'PYTHONUNBUFFERED': '1', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'WANDB_MODE': 'disabled',
          'OGBENCH_DATASET_DIR': '/vol/ogbench_data'})
    .add_local_python_source('hwm_unified')
    .add_local_file(str(REPO / 'scripts/hiql_official/run.py') if REPO else 'run.py', '/root/hiql_run.py')
)


@app.function(image=hiql_image, gpu=GPU, volumes={'/vol': volume}, timeout=8 * 3600, cpu=4.0, memory=16384)
def hiql(run_name: str, args: list[str]):
    """Official HIQL on Minari data: python /root/hiql_run.py --out /vol/runs/<run_name> <args>."""
    out = f'/vol/runs/{run_name}'
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    t0 = time.time()
    with open(f'{out}/stdout.log', 'a') as log:
        code = subprocess.call(['python', '/root/hiql_run.py', '--out', out, *args], stdout=log, stderr=subprocess.STDOUT)
    stop.set()
    Path(f'{out}/MODAL_DONE.txt').write_text(f'exit={code} seconds={time.time() - t0:.0f}\n')
    volume.commit()
    return {'exit': code, 'seconds': time.time() - t0}


@app.function(image=hiql_image, gpu=GPU, volumes={'/vol': volume}, timeout=8 * 3600, cpu=4.0, memory=32768)
def ogbench_main(run_name: str, args: list[str]):
    """Unmodified OGBench training + evaluation: cd /ogbench/impls && python main.py --save_dir /vol/runs/<run_name> <args>."""
    out = f'/vol/runs/{run_name}'
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    t0 = time.time()
    with open(f'{out}/stdout.log', 'a') as log:
        code = subprocess.call(['python', 'main.py', '--save_dir', out, *args], cwd='/ogbench/impls',
                               stdout=log, stderr=subprocess.STDOUT)
    stop.set()
    Path(f'{out}/MODAL_DONE.txt').write_text(f'exit={code} seconds={time.time() - t0:.0f}\n')
    volume.commit()
    return {'exit': code, 'seconds': time.time() - t0}


# Original D4RL AntMaze (gym 0.23 + mujoco-py + MuJoCo 2.1), for literature-comparable results.
d4rl_image = (
    modal.Image.debian_slim(python_version='3.10')
    .apt_install('wget', 'git', 'gcc', 'g++', 'build-essential', 'patchelf', 'libosmesa6-dev', 'libgl1',
                 'libglx-mesa0', 'libglew-dev', 'libglfw3')
    .run_commands('mkdir -p /root/.mujoco && wget -q https://github.com/deepmind/mujoco/releases/download/2.1.0/'
                  'mujoco210-linux-x86_64.tar.gz -O /tmp/m.tgz && tar -xzf /tmp/m.tgz -C /root/.mujoco')
    .env({'LD_LIBRARY_PATH': '/root/.mujoco/mujoco210/bin:/usr/lib/nvidia', 'MUJOCO_GL': 'osmesa',
          'D4RL_DATASET_DIR': '/vol/d4rl', 'PYTHONUNBUFFERED': '1', 'D4RL_SUPPRESS_IMPORT_ERROR': '1'})
    .pip_install('numpy==1.23.5', 'cython<3', 'gym==0.23.1', 'mujoco-py==2.1.2.14', 'h5py', 'termcolor', 'click', 'tqdm', 'imageio',
                 'torch==2.2.2', 'gymnasium==0.29.1')
    .pip_install('git+https://github.com/Farama-Foundation/D4RL@master', extra_options='--no-deps')
    .run_commands('python -c "import mujoco_py; print(mujoco_py.__version__)"')   # compile mujoco-py at build time
)
d4rl_base = d4rl_image
d4rl_image = d4rl_base.add_local_python_source('hwm_unified')


@app.function(image=d4rl_image, gpu=GPU, volumes={'/vol': volume}, timeout=24 * 3600, cpu=4.0, memory=16384)
def train_d4rl(run_name: str, args: list[str]):
    """Same as train(), in the original-D4RL image."""
    run_dir = f'/vol/runs/{run_name}'
    os.makedirs(run_dir, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    cmd = ['python', '-m', 'hwm_unified.train', '--run-dir', run_dir, *args]
    if os.path.exists(f'{run_dir}/last.pt'):
        cmd.append('--resume')
    t0 = time.time()
    with open(f'{run_dir}/stdout.log', 'a') as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    stop.set()
    Path(f'{run_dir}/MODAL_DONE.txt').write_text(f'exit={code} seconds={time.time() - t0:.0f}\n')
    volume.commit()
    return {'exit': code, 'seconds': time.time() - t0}


@app.function(image=d4rl_image, gpu=GPU, volumes={'/vol': volume}, timeout=4 * 3600, cpu=4.0, memory=32768)
def gpu_module_d4rl(name: str, args: list[str]):
    """GPU module in the original-D4RL image (e.g. the top-view position estimator)."""
    t0 = time.time()
    p = subprocess.run(['python', '-m', f'hwm_unified.{name}', *args], capture_output=True, text=True)
    print(p.stdout[-20000:], p.stderr[-20000:])
    volume.commit()
    return {'exit': p.returncode, 'seconds': time.time() - t0, 'tail': (p.stdout + p.stderr)[-3000:]}


@app.function(image=d4rl_image, volumes={'/vol': volume}, timeout=4 * 3600, cpu=4.0, memory=16384)
def module_d4rl(name: str, args: list[str]):
    """CPU-only module in the original-D4RL image; returns the tail of its output."""
    t0 = time.time()
    p = subprocess.run(['python', '-m', f'hwm_unified.{name}', *args], capture_output=True, text=True)
    print(p.stdout[-20000:], p.stderr[-20000:])
    volume.commit()
    cpu_rate, gpu_rate = 4 * 0.0473 + 16 * 0.008, 2.6
    return {'exit': p.returncode, 'seconds': (time.time() - t0) * cpu_rate / gpu_rate, 'wall_seconds': time.time() - t0,
            'tail': (p.stdout + p.stderr)[-3000:]}


# Official HIQL (OGBench impls, JAX) inside the original-D4RL image. NumPy stays at 1.23 for old gym,
# NumPy 1.24 is needed by recent chex; old gym/D4RL are checked to still work with it (smoke test).
d4rl_hiql_image = (
    d4rl_base
    .pip_install('jax[cuda12]==0.4.26', 'flax==0.8.4', 'optax==0.2.2', 'chex==0.1.86', 'distrax==0.1.5',
                 'tensorflow-probability==0.23.0', 'ml_collections', 'numpy==1.24.4')
    .run_commands('git clone https://github.com/seohongpark/ogbench /ogbench')
    .env({'OGBENCH_DIR': '/ogbench', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'})
    .add_local_python_source('hwm_unified')
    .add_local_file(str(REPO / 'scripts/hiql_official/run.py') if REPO else 'run.py', '/root/hiql_run.py')
)


@app.function(image=d4rl_hiql_image, gpu=GPU, volumes={'/vol': volume}, timeout=8 * 3600, cpu=4.0, memory=16384)
def hiql_d4rl(run_name: str, args: list[str]):
    """Official HIQL on original D4RL: python /root/hiql_run.py --out /vol/runs/<run_name> <args>."""
    out = f'/vol/runs/{run_name}'
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    t0 = time.time()
    with open(f'{out}/stdout.log', 'a') as log:
        code = subprocess.call(['python', '/root/hiql_run.py', '--out', out, *args], stdout=log, stderr=subprocess.STDOUT)
    stop.set()
    Path(f'{out}/MODAL_DONE.txt').write_text(f'exit={code} seconds={time.time() - t0:.0f}\n')
    volume.commit()
    return {'exit': code, 'seconds': time.time() - t0}
