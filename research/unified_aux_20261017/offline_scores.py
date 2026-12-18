"""Score cached probability controls and validation-selected beta without new fitting."""

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from research.unified_aux_20261017.api_client import OUTPUT, ROOT, atomic_json
from research.unified_aux_20261016.score_all_backbones import load_probability, load_logits
from research.unified_aux_20261016.score_alpha0p25_tree_llm import metrics, sha256_file

DATASETS = ('cora', 'NTU2012', 'twitch', 'coauthor_dblp')
BETAS = (0., .025, .05, .1, .2, .5, 1., 2.)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # This Windows runtime produced incorrect reductions after enabling four threads.
    torch.set_num_threads(1)
    source = ROOT / 'experiment_artifacts/unified_aux_all_backbones_20261016/main_experiment_summary.json'
    manifest = ROOT / 'experiment_artifacts/unified_aux_all_backbones_20261016/main_results_manifest.json'
    source_manifest = json.loads(manifest.read_text(encoding='utf-8'))
    assert source_manifest['artifacts'][str(source)] == sha256_file(source)
    results = json.loads(source.read_text(encoding='utf-8'))
    inventory = {x['dataset']:x for x in json.loads((ROOT/'experiment_artifacts/unified_aux_v1_20261016/asset_inventory.json').read_text(encoding='utf-8'))}
    rows, beta_rows, selected, completed = [], [], [], []
    for dataset in dict.fromkeys(pair['dataset'] for pair in results.values()):
        snapshot_path = Path(inventory[dataset]['snapshot'])
        snapshot_sha = sha256_file(snapshot_path)
        snapshot = torch.load(snapshot_path, map_location='cpu', weights_only=False)
        x, labels = snapshot['x'].float().cpu(), snapshot['y'].long().cpu()
        classes = int(labels.max())+1
        probabilities = {}
        for key, pair in results.items():
            if pair['dataset'] != dataset:
                continue
            method = pair['method']
            assert snapshot_sha == pair['snapshot_sha256']
            for seed in pair['seeds']:
                raw, masks, raw_sha = load_logits(method,dataset,'raw',seed,len(labels),classes)
                full, fmasks, full_sha = load_logits(method,dataset,'full',seed,len(labels),classes)
                assert raw_sha == pair['by_seed'][str(seed)]['raw_logits_sha256']
                assert full_sha == pair['by_seed'][str(seed)]['full_logits_sha256']
                assert all(torch.equal(masks[k],fmasks[k]) for k in ('train','valid','test'))
                if seed not in probabilities:
                    p, meta = load_probability(dataset,seed,x,labels,masks['train'],classes,snapshot_sha)
                    probabilities[seed] = p,meta,masks
                    for split in ('valid','test'):
                        rows.append(dict(method='P-only',dataset=dataset,seed=seed,split=split,arm='probability_only',
                                         **metrics(p,labels,masks[split],classes),probability_sha256=meta['sha256']))
                p,meta,pmasks = probabilities[seed]
                assert all(torch.equal(masks[k],pmasks[k]) for k in ('train','valid','test'))
                for arm,z in (('raw',raw),('full',full)):
                    for enabled in (False,True):
                        fused = F.log_softmax(z,dim=1)+(pair['beta']*p.clamp_min(1e-12).log() if enabled else 0)
                        for split in ('valid','test'):
                            rows.append(dict(method=method,dataset=dataset,seed=seed,split=split,
                                arm=arm+('_plus_probability' if enabled else ''),beta=pair['beta'] if enabled else 0,
                                **metrics(fused,labels,masks[split],classes),probability_sha256=meta['sha256']))
                if method == 'HGNN' and dataset in DATASETS:
                    base, logp = F.log_softmax(full,dim=1), p.clamp_min(1e-12).log()
                    for beta in BETAS:
                        beta_rows.append(dict(method=method,dataset=dataset,seed=seed,beta=beta,split='valid',
                                              **metrics(base+beta*logp,labels,masks['valid'],classes)))
            completed.append(key)
            atomic_json(OUTPUT/'offline_progress.json',dict(completed_pairs=len(completed),total_pairs=len(results),latest=key))
            print(f'[offline] {len(completed)}/{len(results)} {key}',flush=True)
        del snapshot,x
    for dataset in DATASETS:
        average = {beta:sum(row['acc'] for row in beta_rows if row['dataset']==dataset and row['beta']==beta)/3 for beta in BETAS}
        best = max(BETAS,key=lambda beta:(average[beta],-beta))
        for seed in (400,401,402):
            snapshot = torch.load(Path(inventory[dataset]['snapshot']),map_location='cpu',weights_only=False)
            x,labels = snapshot['x'].float().cpu(),snapshot['y'].long().cpu()
            classes = int(labels.max())+1
            full,masks,_ = load_logits('HGNN',dataset,'full',seed,len(labels),classes)
            p,_ = load_probability(dataset,seed,x,labels,masks['train'],classes,sha256_file(Path(inventory[dataset]['snapshot'])))
            selected.append(dict(method='HGNN',dataset=dataset,seed=seed,beta=best,selection='mean_validation_accuracy_then_smaller_beta',
                                 **metrics(F.log_softmax(full,dim=1)+best*p.clamp_min(1e-12).log(),labels,masks['test'],classes)))
    write_csv(OUTPUT/'offline_controls.csv',rows)
    write_csv(OUTPUT/'beta_validation.csv',beta_rows)
    write_csv(OUTPUT/'beta_validation_selected_test.csv',selected)
    atomic_json(OUTPUT/'offline_provenance.json',dict(source=str(source),sha256=sha256_file(source),pairs=len(completed),
        beta_candidates=BETAS,selection='mean validation Accuracy across seed400-402; test scored only after selection',new_training=False,new_api=False))
    atomic_json(OUTPUT/'offline_progress.json',dict(status='complete',completed_pairs=len(completed),total_pairs=len(results),rows=len(rows)))


if __name__ == '__main__':
    main()
