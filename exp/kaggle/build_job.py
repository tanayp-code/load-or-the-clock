#!/usr/bin/env python3
"""Build a Kaggle script kernel that runs rac.py configs on 2x T4 with several workers per GPU.

usage: build_job.py <slug> <configs.txt> [--workers 4] [--datasets a,b] [--timeout_h 11]
configs.txt: one rac.py argument string per line (# comments allowed).
Configs are spread over workers by estimated cost (longest first); worker w uses GPU w % 2.
Output folder: exp/kaggle/job_<slug>/ (kernel.py + kernel-metadata.json).
"""
import os
import sys
import json
import base64
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))


def cost(cfg):
    c = 1.0
    if '--model anchor' in cfg or '--model both' in cfg:
        c = 2.2
    elif '--model film' in cfg:
        c = 1.1
    if '--jitter' in cfg:
        c += 0.3
    if '--epochs' in cfg:
        c *= int(cfg.split('--epochs')[1].split()[0]) / 12
    if '--arch lee' in cfg:
        c *= 1.5
    if '--split window' in cfg and '--n_folds' in cfg:
        c *= int(cfg.split('--n_folds')[1].split()[0]) / 21
    if '--ft_mode' in cfg and 'full' in cfg.split('--ft_mode')[1].split()[0]:
        c += 0.3
    if '--folds' in cfg:                 # only some folds: scale by their share of the config's folds
        nf = len(cfg.split('--folds')[1].split()[0].split(','))
        c *= nf / (int(cfg.split('--n_folds')[1].split()[0]) if '--split window' in cfg and '--n_folds' in cfg else 21)
    if '--mods' in cfg:
        n = len(cfg.split('--mods')[1].split()[0].split(','))
        c *= 0.55 + 0.15 * n
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slug'); ap.add_argument('configs')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--datasets', default='embracetheson/cldrive-common-rest')
    a = ap.parse_args()
    cfgs = [l.strip() for l in open(a.configs) if l.strip() and not l.strip().startswith('#')]
    queues, load = [[] for _ in range(a.workers)], [0.0] * a.workers
    for c in sorted(cfgs, key=cost, reverse=True):
        w = load.index(min(load)); queues[w].append(c); load[w] += cost(c)
    code = base64.b64encode(open(os.path.join(HERE, '..', 'rac', 'rac.py'), 'rb').read()).decode()
    launcher = f'''import base64, os, subprocess, time, json
os.makedirs("/kaggle/working/logs", exist_ok=True); os.makedirs("/kaggle/working/res", exist_ok=True)
open("/kaggle/working/rac.py", "wb").write(base64.b64decode("{code}"))
queues = {json.dumps(queues)}
os.system("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g | head -2")
def run(w, cfgs):
    cmd = " ; ".join(f"python /kaggle/working/rac.py {{c}} > /kaggle/working/logs/w{{w}}_{{i}}.txt 2>&1" for i, c in enumerate(cfgs))
    return subprocess.Popen(cmd, shell=True, env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(w % 2)}})
procs = [run(w, q) for w, q in enumerate(queues) if q]
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    done = sum(1 for l in open("/kaggle/working/res/summary.jsonl")) if os.path.exists("/kaggle/working/res/summary.jsonl") else 0
    print(f"{{time.time() - t0:.0f}}s configs done {{done}}/{len(cfgs)}", flush=True)
os.system("grep -l -E 'Traceback|Error' /kaggle/working/logs/*.txt; tail -n 2 /kaggle/working/logs/*.txt")
print("exit codes", [p.returncode for p in procs], "total", round(time.time() - t0), "s")
'''
    job = os.path.join(HERE, f'job_{a.slug}')
    os.makedirs(job, exist_ok=True)
    open(os.path.join(job, 'kernel.py'), 'w').write(launcher)
    json.dump({"id": f"embracetheson/{a.slug}", "title": a.slug, "code_file": "kernel.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
               "dataset_sources": a.datasets.split(','), "competition_sources": [], "kernel_sources": []},
              open(os.path.join(job, 'kernel-metadata.json'), 'w'), indent=1)
    print('built', job, '| configs', len(cfgs), '| est. load per worker', [round(x, 1) for x in load])
    for w, q in enumerate(queues):
        print(f'  w{w} (gpu{w % 2}):', len(q), 'configs')


if __name__ == '__main__':
    main()
