"""Run resumable ablations on one worker per GPU and audit every saved seed."""

from __future__ import annotations

import argparse
import csv
import json
import msvcrt
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from research.unified_aux_20261017.api_client import OUTPUT,ROOT,CHAT_MODELS,atomic_json
from research.unified_aux_20261017.assets import DATASETS,inventory,text_cache
from research.unified_aux_20261016.run_all_backbones import completed
from research.unified_aux_20261016.score_all_backbones import load_probability
from research.unified_aux_20261016.score_alpha0p25_tree_llm import metrics,sha256_file,BETAS
from dhgbench.lib_utils.experiment_recorder import hash_split

MAIN=ROOT/'experiment_artifacts/unified_aux_all_backbones_20261016'
LOCK=threading.Lock()
STOP=threading.Event()
SNAPSHOTS={}
PROBABILITIES={}


def cases() -> list[dict]:
    jobs=[]
    def add(dataset,method,variant,arm='full',family='modules',**kwargs):
        for seed in (400,401,402):
            jobs.append(dict(id=f'job-{len(jobs):04d}',dataset=dataset,method=method,variant=variant,
                family=family,arm=arm,seed=seed,alpha=.25,gamma=1.,dim=512,control='none',**kwargs))
    for method in ('HGNN','UniGCNII','AllSetformer'):
        for dataset in DATASETS:
            add(dataset,method,'raw','raw','anchor',reuse=True)
            add(dataset,method,'full',reuse=True)
            for arm in ('width','struct','align'):add(dataset,method,arm,arm)
    for dataset in DATASETS:
        for control in ('random_prototype','shuffle_struct','shuffle_align'):
            add(dataset,'HGNN',control,family='semantics',control_value=control)
        for alpha in (0.,.0625,.125,.5,1.):
            add(dataset,'HGNN',f'alpha_{alpha}',family='alpha',alpha_value=alpha)
        for gamma in (0.,.5,2.):
            add(dataset,'HGNN',f'gamma_{gamma}',family='gamma',gamma_value=gamma)
        for dim in (128,256):add(dataset,'HGNN',f'dim_{dim}',family='dimension',dim_value=dim)
        for model in CHAT_MODELS:
            for encoder in ('local','cloud'):
                asset=OUTPUT/'assets'/dataset/f'{model}__{encoder}'
                add(dataset,'HGNN',f'llm_{model}_{encoder}',family='llm' if encoder=='local' else 'llm_encoder',
                    struct_path=str(asset/'prototype_llm_nodes.pt'),asset_ready=str(asset/'ready.json'),llm=model,encoder=encoder)
        asset=OUTPUT/'assets'/dataset/'legacy__cloud'
        add(dataset,'HGNN','cloud_structure',family='encoder',struct_path=str(asset/'prototype_llm_nodes.pt'),
            asset_ready=str(asset/'ready.json'),encoder='cloud')
        for k in (4,8,32):
            asset=OUTPUT/'assets'/dataset/f'{CHAT_MODELS[1]}__k{k}__local'
            add(dataset,'HGNN',f'k_{k}',family='K',struct_path=str(asset/'prototype_llm_nodes.pt'),
                asset_ready=str(asset/'ready.json'),llm=CHAT_MODELS[1],k=k)
    cloud_text=OUTPUT/'assets/cora/cloud_text.pt'
    for variant in ('cloud_text','cloud_both'):
        kwargs=dict(text_path=str(cloud_text),text_ready=str(cloud_text.with_suffix('.pt.meta.json')))
        if variant=='cloud_both':
            kwargs.update(struct_path=str(OUTPUT/'assets/cora/legacy__cloud/prototype_llm_nodes.pt'),
                          asset_ready=str(OUTPUT/'assets/cora/legacy__cloud/ready.json'))
        add('cora','HGNN',variant,family='encoder',**kwargs)
    for job in jobs:
        for field in ('alpha','gamma','dim','control'):
            if field+'_value' in job:job[field]=job.pop(field+'_value')
    return jobs


def gpu_state() -> dict:
    result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=15,check=True)
    values={f'cuda:{index.strip()}':int(free.strip()) for index,free in (line.split(',') for line in result.stdout.splitlines())}
    if not all(f'cuda:{i}' in values for i in (1,2,3)):raise RuntimeError('Required GPU unavailable')
    return values


def paths(job: dict) -> tuple[Path,Path]:
    return OUTPUT/'runs'/job['id'],OUTPUT/'logits'/job['id']/job['dataset']


def ready(job: dict) -> bool:
    return all(Path(job[key]).is_file() for key in ('asset_ready','text_ready') if key in job)


def infeasible_reason(job: dict, assets: dict) -> str | None:
    if job['family']!='K':return None
    expected=f"{job['dataset']}/k{job['k']}"
    for entry in assets.get('failed',[])+assets.get('infeasible',[]):
        if entry['task']==expected and 'fails the predeclared occupancy gate' in entry['error']:
            return entry['error']
    return None


def command(job: dict, device: str) -> list[str]:
    inv=inventory()[job['dataset']]
    results,logits=paths(job)
    args=[sys.executable,'-m','llmHG.train_task','--dname',job['dataset'],'--task_type','node_cls',
        '--method',job['method'],'--is_default','True','--num_seeds','1','--seed_offset',str(job['seed']),
        '--device',device,'--results_dir',str(results),'--run_name',job['id'],
        '--dataset_snapshot',inv['snapshot'],'--snapshot_only','--report_macro_f1','--save_logits_dir',str(logits.parent),
        '--unified_arm',job['arm'],'--unified_struct_alpha',str(job['alpha']),
        '--unified_align_alpha',str(job['gamma']),'--unified_block_dim',str(job['dim']),
        '--unified_control',job['control'],'--unified_control_seed',str(job['seed'])]
    if job['arm'] in ('struct','full'):
        args+=['--unified_struct_emb',job.get('struct_path',inv['valid'][0]['embedding'])]
    if job['dataset']=='cora' and job['arm'] in ('align','full'):
        args+=['--unified_text_emb',job.get('text_path',str(text_cache()))]
    return args


def score(job: dict, source: Path) -> dict:
    dataset,seed=job['dataset'],job['seed']
    if dataset not in SNAPSHOTS:
        snap=Path(inventory()[dataset]['snapshot'])
        SNAPSHOTS[dataset]=(torch.load(snap,map_location='cpu',weights_only=False),sha256_file(snap))
    snapshot,snap_sha=SNAPSHOTS[dataset]
    labels=snapshot['y'].long().cpu()
    classes=int(labels.max())+1
    saved=torch.load(source,map_location='cpu',weights_only=False)
    z=saved['logits'].float().cpu()
    masks={k:torch.as_tensor(v,dtype=torch.bool).cpu() for k,v in saved['masks'].items()}
    if z.shape!=(len(labels),classes) or not bool(torch.isfinite(z).all()):raise ValueError('Invalid saved logits')
    main=json.loads((MAIN/'main_experiment_summary.json').read_text(encoding='utf-8'))
    baseline=main[job['method']+'/'+dataset]
    if hash_split(masks)!=baseline['by_seed'][str(seed)]['split_sha256']:raise ValueError('Split differs from frozen main experiment')
    if (dataset,seed) not in PROBABILITIES:
        PROBABILITIES[dataset,seed]=load_probability(dataset,seed,snapshot['x'].float().cpu(),labels,masks['train'],classes,snap_sha)
    p,meta=PROBABILITIES[dataset,seed]
    beta=BETAS.get(dataset,1.)
    values={}
    for split in ('valid','test'):
        values[split]=dict(base=metrics(z,labels,masks[split],classes),
            plus_probability=metrics(F.log_softmax(z,dim=1)+beta*p.clamp_min(1e-12).log(),labels,masks[split],classes))
    return dict(job=job,source_logits=str(source),logits_sha256=sha256_file(source),split_sha256=hash_split(masks),
                probability=meta,beta=beta,metrics=values)


def progress(jobs: list[dict], states: dict) -> None:
    counts=Counter(states.get(job['id'],{}).get('status','pending') for job in jobs)
    atomic_json(OUTPUT/'training_progress.json',dict(updated_at=datetime.now().astimezone().isoformat(),total=len(jobs),counts=counts,
        active=[states[job['id']] for job in jobs if states.get(job['id'],{}).get('status')=='running']))
    lines=['# 消融与超参数实时进度','',f'- 更新：{datetime.now().astimezone().isoformat()}',
        f'- 共{len(jobs)}个单seed任务；状态：'+', '.join(f'{k}={v}' for k,v in counts.items()),
        '- 数据：Cora、NTU2012、Twitch、DBLP-CA；GPU1–3每卡最多一个训练任务。',
        '- 主实验冻结；API资产与CPU评分分别见asset_progress.json、offline_progress.json。','',
        '| GPU | 任务 | 网络/数据集/变体 | seed |','|---|---|---|---:|']
    for job in jobs:
        state=states.get(job['id'],{})
        if state.get('status')=='running':lines.append(f"| {state['device']} | {job['id']} | {job['method']}/{job['dataset']}/{job['variant']} | {job['seed']} |")
    (OUTPUT/'progress.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run() -> None:
    torch.set_num_threads(1)
    active=subprocess.run(['powershell.exe','-NoProfile','-Command',
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*llmHG.train_task*' -and $_.CommandLine -like '*unified_aux_ablations_20261017*' } | Select-Object ProcessId | ConvertTo-Json -Compress"],
        capture_output=True,text=True,timeout=15,check=True)
    if active.stdout.strip():raise RuntimeError('Existing ablation training children found; refusing duplicate scheduling')
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=(OUTPUT/'runner.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('An ablation runner is already active') from None
    jobs=cases()
    existing=OUTPUT/'jobs.json'
    if existing.is_file() and json.loads(existing.read_text(encoding='utf-8'))!=jobs:
        raise ValueError('Existing task inventory differs; preserve it before changing the campaign')
    atomic_json(existing,jobs)
    states={}
    for job in jobs:
        path=OUTPUT/'status'/f"{job['id']}.json"
        if path.is_file():
            state=json.loads(path.read_text(encoding='utf-8'))
            if state['status'] in ('complete','failed','infeasible'):states[job['id']]=state
    def record(job,value):
        value={**value,'job_id':job['id']}
        states[job['id']]=value
        atomic_json(OUTPUT/'status'/f"{job['id']}.json",value)
        progress(jobs,states)
    # Reused anchors are still checked against the current immutable source hashes.
    for job in jobs:
        if job.get('reuse') and job['id'] not in states:
            source=MAIN/'logits'/job['method']/job['dataset']/job['arm']/job['dataset']/f"seed-{job['seed']}.pt"
            result=score(job,source)
            atomic_json(OUTPUT/'scores'/f"{job['id']}.json",result)
            record(job,dict(status='complete',reused=True))
    def worker(device):
        while not STOP.is_set():
            try:free=gpu_state()[device]
            except Exception as exc:
                STOP.set();atomic_json(OUTPUT/'gpu_failure.json',dict(error=str(exc),device=device,time=datetime.now().isoformat()));return
            if free<22*1024:
                STOP.wait(10);continue
            with LOCK:
                pending=[job for job in jobs if job['id'] not in states]
                asset_file=OUTPUT/'asset_progress.json'
                asset_state=json.loads(asset_file.read_text(encoding='utf-8')) if asset_file.is_file() else {}
                for candidate in pending:
                    reason=infeasible_reason(candidate,asset_state)
                    if reason:record(candidate,dict(status='infeasible',reason=reason,failure_type='label_free_occupancy_gate',not_oom=True))
                pending=[job for job in pending if job['id'] not in states]
                available=[job for job in pending if ready(job)]
                if not available:
                    active=any(v.get('status')=='running' for v in states.values())
                    if not pending and not active:return
                    asset_file=OUTPUT/'asset_progress.json'
                    asset_state=json.loads(asset_file.read_text(encoding='utf-8')) if asset_file.is_file() else {}
                    if not active and asset_state.get('status') in ('complete','finished_with_failures'):return
                    job=None
                else:
                    job=available[0];record(job,dict(status='running',device=device,started_at=datetime.now().isoformat()))
            if job is None:STOP.wait(10);continue
            results,logits=paths(job)
            log=OUTPUT/'logs'/f"{job['id']}.log"
            log.parent.mkdir(parents=True,exist_ok=True)
            if log.exists():shutil.copy2(log,log.with_name(log.stem+f'.history-{time.time_ns()}.log'))
            started=time.monotonic()
            try:
                if not completed(results,job['id'],(job['seed'],),logits):
                    with log.open('w',encoding='utf-8') as handle:
                        process=subprocess.run(command(job,device),cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                            timeout=3600,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                                'PYTHONIOENCODING':'utf-8','DHGBENCH_RESUME_SEEDS':'1','DHGBENCH_EPOCH_CHECKPOINT':'1'})
                    if process.returncode!=0:raise RuntimeError(f'Training exited {process.returncode}; see {log}')
                if not completed(results,job['id'],(job['seed'],),logits):raise RuntimeError('No complete manifest/logit pair')
                result=score(job,logits/f"seed-{job['seed']}.pt")
                result.update(seconds=time.monotonic()-started,device=device,log=str(log))
                atomic_json(OUTPUT/'scores'/f"{job['id']}.json",result)
                with LOCK:record(job,dict(status='complete',device=device,seconds=result['seconds']))
                print('[complete] '+job['id']+' '+job['variant'],flush=True)
            except Exception as exc:
                with LOCK:record(job,dict(status='failed',error=str(exc),device=device,log=str(log)))
                print('[failed] '+job['id']+' '+str(exc),flush=True)
    gpu_state()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,('cuda:1','cuda:2','cuda:3')))
    progress(jobs,states)
    report()


def report() -> None:
    rows=[]
    for path in sorted((OUTPUT/'scores').glob('*.json')):
        item=json.loads(path.read_text(encoding='utf-8'));job=item['job']
        for split,values in item['metrics'].items():
            for arm,scores in values.items():
                rows.append({**job,'split':split,'prediction':arm,**scores,'split_sha256':item['split_sha256'],
                             'logits_sha256':item['logits_sha256']})
    if not rows:return
    with (OUTPUT/'ablation_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        fields=list(dict.fromkeys(key for row in rows for key in row));writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    report() if args.report_only else run()
