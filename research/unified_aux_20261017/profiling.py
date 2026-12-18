"""Matched HGNN raw/full resource measurements after the primary queue finishes."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from research.unified_aux_20261017.api_client import OUTPUT,ROOT,atomic_json
from research.unified_aux_20261017.assets import DATASETS
from research.unified_aux_20261017.campaign import command,gpu_state,score,paths


def main() -> None:
    import torch
    torch.set_num_threads(1)
    from pathlib import Path
    tasks=[]
    for dataset in DATASETS:
        for arm in ('raw','full'):
            for seed in (400,401,402):
                tasks.append(dict(id=f'perf-{dataset}-{arm}-{seed}',dataset=dataset,method='HGNN',variant=arm,
                    arm=arm,seed=seed,alpha=.25,gamma=1.,dim=512,control='none'))
    atomic_json(OUTPUT/'profiling_jobs.json',tasks)
    def worker(item):
        index,device=item
        for job in tasks[index::3]:
            target=OUTPUT/'profiling'/f"{job['id']}.json"
            if target.is_file() and json.loads(target.read_text(encoding='utf-8')).get('status')=='complete':continue
            if gpu_state()[device]<22*1024:raise RuntimeError('Insufficient GPU memory for isolated profiling')
            cmd=command(job,device)
            cmd=[sys.executable,'-m','research.unified_aux_20261017.profile_training',str(target),*cmd[3:]]
            log=OUTPUT/'profiling'/f"{job['id']}.log";log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('w',encoding='utf-8') as handle:
                completed=subprocess.run(cmd,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,timeout=3600,
                    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','DHGBENCH_EPOCH_CHECKPOINT':'0','PYTHONIOENCODING':'utf-8'})
            if completed.returncode!=0:raise RuntimeError(f'Profiling failed; {log}')
            _,logits=paths(job)
            # Resource reruns must still use the same split as the frozen experiment.
            result=score(job,logits/f"seed-{job['seed']}.pt")
            atomic_json(OUTPUT/'profiling'/f"{job['id']}.audit.json",result)
            print('[profile complete] '+job['id'],flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(worker,enumerate(('cuda:1','cuda:2','cuda:3'))))
    atomic_json(OUTPUT/'profiling_complete.json',dict(status='complete',tasks=len(tasks)))


if __name__=='__main__':main()
