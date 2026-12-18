"""Audit source hashes and explicitly close preprocessing-infeasible configurations."""

import json
import re
import shutil
from pathlib import Path

import torch

from research.unified_aux_20261017.api_client import OUTPUT,CHAT_MODELS,atomic_json
from research.unified_aux_20261016.score_alpha0p25_tree_llm import sha256_file


def main() -> None:
    torch.set_num_threads(1)
    assets=json.loads((OUTPUT/'asset_progress.json').read_text(encoding='utf-8'))
    jobs=json.loads((OUTPUT/'jobs.json').read_text(encoding='utf-8'))
    infeasible=[];failed=[]
    history=OUTPUT/'history';history.mkdir(exist_ok=True)
    if not (history/'asset_progress.pre_audit.json').exists():shutil.copy2(OUTPUT/'asset_progress.json',history/'asset_progress.pre_audit.json')
    for error in assets.get('failed',[]):
        if error['task'].startswith('cora/probabilities/'):
            model=error['task'].split('/')[-1]
            repaired=OUTPUT/'probabilities'/model/'ready.json'
            if repaired.is_file():
                metadata=json.loads(repaired.read_text(encoding='utf-8'))
                assert sha256_file(repaired.parent/'cora.pt')==metadata['probability_sha256']
                assets.setdefault('recovered',[]).append(error)
                if error['task'] not in assets.setdefault('complete',[]):assets['complete'].append(error['task'])
                continue
        match=re.fullmatch(r'([^/]+)/k(\d+)',error['task'])
        if match and 'fails the predeclared occupancy gate' in error['error']:
            dataset,k=match[1],int(match[2]);infeasible.append(error)
            for job in jobs:
                if job['dataset']==dataset and job.get('k')==k and job['family']=='K':
                    atomic_json(OUTPUT/'status'/f"{job['id']}.json",dict(job_id=job['id'],status='infeasible',
                        reason=error['error'],failure_type='label_free_occupancy_gate',not_oom=True))
        else:failed.append(error)
    infeasible=assets.get('infeasible',[])+infeasible
    assets.update(failed=failed,infeasible=infeasible,
        status='finished_with_failures' if failed else 'complete_with_infeasible' if infeasible else 'complete')
    atomic_json(OUTPUT/'asset_progress.json',assets)
    checked=[]
    for ready_path in sorted((OUTPUT/'assets').glob('*/*/ready.json')):
        ready=json.loads(ready_path.read_text(encoding='utf-8'))
        for source,digest in ready['files'].items():assert sha256_file(Path(source))==digest
        manifest_path=ready_path.parent/'prototype_manifest.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if '__k' in manifest.get('comparison_llm',''):
            original=json.loads(Path(manifest['source_manifest']).read_text(encoding='utf-8'))
            actual=original['comparison_llm']
            assert actual in CHAT_MODELS
            backup=OUTPUT/'assets_history'/ready_path.parent.parent.name/ready_path.parent.name
            backup.mkdir(parents=True,exist_ok=True)
            shutil.copy2(manifest_path,backup/'prototype_manifest.before_alias_normalization.json')
            shutil.copy2(ready_path,backup/'ready.before_alias_normalization.json')
            manifest.update(asset_alias=manifest['comparison_llm'],comparison_llm=actual)
            atomic_json(manifest_path,manifest)
            ready.update(asset_alias=ready_path.parent.name,llm=actual)
            ready['files'][str(manifest_path)]=sha256_file(manifest_path)
            atomic_json(ready_path,ready)
        vectors=torch.load(ready_path.parent/'prototype_llm_nodes.pt',map_location='cpu',weights_only=True)
        assert vectors.shape==(manifest['num_nodes'],512) and bool(torch.isfinite(vectors).all())
        checked.append(str(ready_path))
    scores=[]
    for path in (OUTPUT/'scores').glob('*.json'):
        result=json.loads(path.read_text(encoding='utf-8'))
        assert sha256_file(Path(result['source_logits']))==result['logits_sha256']
        scores.append(path.stem)
    from research.unified_aux_20261017.campaign import progress,MAIN
    states={path.stem:json.loads(path.read_text(encoding='utf-8')) for path in (OUTPUT/'status').glob('*.json')}
    progress(jobs,states)
    main=json.loads((MAIN/'main_results_manifest.json').read_text(encoding='utf-8'))
    for source,digest in main['artifacts'].items():assert sha256_file(Path(source))==digest
    k16=json.loads((OUTPUT/'k16_preparation_audit.json').read_text(encoding='utf-8'))
    assert len(k16)==4 and all(row['assignment_equal'] and row['prompts_equal'] for row in k16)
    cache_counts={}
    for path in (OUTPUT/'api_cache').glob('*/*.json'):
        value=json.loads(path.read_text(encoding='utf-8'))
        requested=value['signature']['model']
        if value['signature']['kind']=='chat':assert value['response']['model']==requested
        cache_counts[requested]=cache_counts.get(requested,0)+1
    atomic_json(OUTPUT/'audit.json',dict(checked_structural_assets=len(checked),checked_logit_hashes=len(scores),
        infeasible=infeasible,unresolved_asset_failures=failed,api_caches_by_requested_model=cache_counts,
        exact_chat_model_ids_verified=True,main_result_hashes_unchanged=True,k16_preparation_matches=True))
    print(json.dumps(dict(checked_structural_assets=len(checked),checked_logit_hashes=len(scores),infeasible=len(infeasible),failed=len(failed))))


if __name__=='__main__':main()
