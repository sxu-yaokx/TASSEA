"""Build independently attributed LLM/encoder/K assets without altering old caches."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from research.unified_aux_20261017.api_client import atomic_json,chat,embeddings
from research.unified_aux_20261017.project_config import DATASETS, EMBED_MODEL, OUTPUT, ROOT, CHAT_MODELS
from llmHG.prototype_pipeline import _validate_answers,prepare,sha256_file

INVENTORY = ROOT/'experiment_artifacts/unified_aux_v1_20261016/asset_inventory.json'
LOCAL = None


def inventory() -> dict:
    return {row['dataset']:row for row in json.loads(INVENTORY.read_text(encoding='utf-8'))}


def text_cache() -> Path:
    return ROOT/'llmHG/data/text_emb/cora/title_abstract_llm-none-title-only_emb-Qwen-Qwen3-Embedding-0.6B_dim-512.pt'


def encode(texts: list[str], encoder: str) -> torch.Tensor:
    global LOCAL
    if encoder == 'local':
        from sentence_transformers import SentenceTransformer
        if LOCAL is None:
            LOCAL = SentenceTransformer('Qwen/Qwen3-Embedding-0.6B',device='cpu',local_files_only=True,trust_remote_code=True)
        values = LOCAL.encode(texts,batch_size=4,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        return F.normalize(torch.tensor(np.asarray(values,dtype=np.float32)[:,:512]),dim=1)
    batches = []
    for start in range(0,len(texts),20):
        result = embeddings(texts[start:start+20])['response']['data']
        ordered = sorted(result,key=lambda item:item['index'])
        assert [item['index'] for item in ordered] == list(range(len(ordered)))
        batches.extend(item['embedding'] for item in ordered)
    values = torch.tensor(batches,dtype=torch.float32)
    if values.shape != (len(texts),512) or not torch.isfinite(values).all():
        raise ValueError('Cloud encoder returned invalid vectors')
    return F.normalize(values,dim=1)


def publish_structure(dataset: str, folder: Path, llm: str, encoder: str) -> Path:
    target = OUTPUT/'assets'/dataset/f'{llm}__{encoder}'
    ready = target/'ready.json'
    if ready.is_file():
        record=json.loads(ready.read_text(encoding='utf-8'))
        if all(sha256_file(Path(file))==digest for file,digest in record['files'].items()):return ready
        raise ValueError(f'Existing asset changed: {target}')
    manifest = json.loads((folder/'prototype_manifest.json').read_text(encoding='utf-8'))
    texts,audit = _validate_answers(folder/'prototype_answers.tsv',manifest['num_prototypes'],dataset)
    prototypes=encode(texts,encoder)
    assignment=torch.tensor(pd.read_csv(folder/'prototype_assignments.csv')['prototype_id'].to_numpy(),dtype=torch.long)
    target.mkdir(parents=True,exist_ok=True)
    torch.save(prototypes,target/'llm_prototypes.pt')
    torch.save(prototypes[assignment],target/'prototype_llm_nodes.pt')
    manifest=copy.deepcopy(manifest)
    manifest.update(dataset=dataset,encoder=EMBED_MODEL if encoder=='cloud' else 'qwen3',
        comparison_llm=llm,embedding_dim=512,answer_sha256=sha256_file(folder/'prototype_answers.tsv'),
        node_embedding_sha256=sha256_file(target/'prototype_llm_nodes.pt'),
        prototype_embedding_sha256=sha256_file(target/'llm_prototypes.pt'),
        source_manifest=str(folder/'prototype_manifest.json'),source_answer_file=str(folder/'prototype_answers.tsv'),
        answer_audit=audit)
    atomic_json(target/'prototype_manifest.json',manifest)
    files=[target/'llm_prototypes.pt',target/'prototype_llm_nodes.pt',target/'prototype_manifest.json']
    atomic_json(ready,dict(files={str(p):sha256_file(p) for p in files},llm=llm,encoder=encoder))
    return ready


def query_prototypes(dataset: str, source: Path, model: str, alias: str | None = None) -> Path:
    target=OUTPUT/'prompts'/dataset/(alias or model)
    target.mkdir(parents=True,exist_ok=True)
    questions=pd.read_csv(source/'prototype_questions.csv')
    def one(row: dict) -> dict:
        result=chat(model,str(row['question']))
        content=result['response']['choices'][0]['message']['content']
        parsed=json.loads(content)
        return dict(node_idx=int(row['node_idx']),answer=json.dumps(parsed,ensure_ascii=False,sort_keys=True))
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers=list(pool.map(one,questions.to_dict('records')))
    pd.DataFrame(answers).sort_values('node_idx').to_csv(target/'prototype_answers.tsv',sep='\t',index=False)
    for name in ('prototype_questions.csv','prototype_assignments.csv'):
        (target/name).write_bytes((source/name).read_bytes())
    manifest=json.loads((source/'prototype_manifest.json').read_text(encoding='utf-8'))
    manifest.update(comparison_llm=model,source_manifest=str(source/'prototype_manifest.json'),
        answer_file=str(target/'prototype_answers.tsv'),answer_sha256=sha256_file(target/'prototype_answers.tsv'))
    atomic_json(target/'prototype_manifest.json',manifest)
    _validate_answers(target/'prototype_answers.tsv',manifest['num_prototypes'],dataset)
    return target


def cora_text() -> None:
    from llmHG.encode_text import load_default_texts
    target=OUTPUT/'assets/cora/cloud_text.pt'
    if target.is_file() and target.with_suffix('.pt.meta.json').is_file():
        if sha256_file(target)==json.loads(target.with_suffix('.pt.meta.json').read_text(encoding='utf-8'))['embedding_sha256']:return
        raise ValueError('Cloud text cache changed')
    texts=load_default_texts('cora','text_rich')
    values=encode(texts,'cloud')
    target.parent.mkdir(parents=True,exist_ok=True)
    torch.save(values,target)
    metadata=json.loads(text_cache().with_suffix('.pt.meta.json').read_text(encoding='utf-8'))
    metadata.update(enc_model=EMBED_MODEL,embedding_sha256=sha256_file(target),shape=list(values.shape),
        provider='dashscope_workspace',answer_used_in_text=False)
    atomic_json(target.with_suffix('.pt.meta.json'),metadata)


def cora_probabilities(model: str) -> None:
    from llmHG.cora_cached_label_features import CORA_DATASET_LABEL_ORDER,load_label_confidence,build_class_features,CORA_CLASSES
    target=OUTPUT/'probabilities'/model
    target.mkdir(parents=True,exist_ok=True)
    if (target/'ready.json').is_file():return
    questions=pd.read_csv(ROOT/'llmHG/data/response/text_rich/cora/question.csv')
    count=0
    def one(item: tuple) -> dict:
        nonlocal count
        index,prompt=item
        result=chat(model,str(prompt))
        parsed=json.loads(result['response']['choices'][0]['message']['content'])
        if parsed.get('label') not in CORA_CLASSES or not 0<=float(parsed.get('confidence',-1))<=1:
            raise ValueError(f'Invalid class/confidence for node {index}')
        count+=1
        if count%20==0:atomic_json(target/'progress.json',dict(completed=count,total=len(questions),model=model))
        return dict(node_idx=index,answer=json.dumps(parsed,ensure_ascii=False))
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers=list(pool.map(one,enumerate(questions['question'])))
    answer_file=target/'answers.tsv'
    pd.DataFrame(answers).sort_values('node_idx').to_csv(answer_file,sep='\t',index=False)
    labels,confidence=load_label_confidence(answer_file)
    value=build_class_features(labels,confidence)
    order=[CORA_CLASSES.index(name) for name in CORA_DATASET_LABEL_ORDER]
    value=value[:,order]
    torch.save(value,target/'cora.pt')
    atomic_json(target/'ready.json',dict(model=model,uses_gold_labels=False,uses_splits=False,
        class_order=list(CORA_DATASET_LABEL_ORDER),source_prompt_sha256=sha256_file(ROOT/'llmHG/data/response/text_rich/cora/question.csv'),
        probability_sha256=sha256_file(target/'cora.pt'),shape=list(value.shape)))


def main() -> None:
    from types import SimpleNamespace
    torch.set_num_threads(1)
    inv=inventory()
    successes,failures=[],[]
    def run(name,fn):
        try:
            fn();successes.append(name);print('[asset complete] '+name,flush=True)
        except Exception as exc:
            failures.append(dict(task=name,error=str(exc)));print('[asset failed] '+name+': '+str(exc),flush=True)
        atomic_json(OUTPUT/'asset_progress.json',dict(status='running',complete=successes,failed=failures))
    for dataset in DATASETS:
        source=Path(inv[dataset]['valid'][0]['manifest']).parent
        run(f'{dataset}/legacy/cloud',lambda d=dataset,s=source:publish_structure(d,s,'legacy','cloud'))
    run('cora/cloud_text',cora_text)
    for dataset in DATASETS:
        source=Path(inv[dataset]['valid'][0]['manifest']).parent
        for model in CHAT_MODELS:
            def build(d=dataset,s=source,m=model):
                folder=query_prototypes(d,s,m)
                publish_structure(d,folder,m,'local')
                publish_structure(d,folder,m,'cloud')
            run(f'{dataset}/{model}/structure',build)
    # K sensitivity uses the same explicitly named model at every K, including K16.
    for dataset in DATASETS:
        source=Path(inv[dataset]['valid'][0]['manifest']).parent
        m=json.loads((source/'prototype_manifest.json').read_text(encoding='utf-8'))
        for k in (4,8,32):
            def build_k(d=dataset,k=k,m=m):
                folder=OUTPUT/'k_prepared'/d/f'k{k}'
                if not (folder/'prototype_manifest.json').is_file():
                    prepare(SimpleNamespace(dataset=d,output_dir=folder,snapshot=Path(inv[d]['snapshot']),
                        num_prototypes=k,iterations=m.get('iterations',100),prototype_method=m.get('prototype_method','kmeans'),
                        max_singleton_fraction=.1,max_lt5_fraction=.1,dim=512,control_seed=0))
                queried=query_prototypes(d,folder,CHAT_MODELS[1],CHAT_MODELS[1]+f'__k{k}')
                publish_structure(d,queried,CHAT_MODELS[1]+f'__k{k}','local')
            # query_prototypes resolves the true model separately from the output alias.
            run(f'{dataset}/k{k}',build_k)
    for model in CHAT_MODELS:
        run('cora/probabilities/'+model,lambda model=model:cora_probabilities(model))
    atomic_json(OUTPUT/'asset_progress.json',dict(status='complete' if not failures else 'finished_with_failures',complete=successes,failed=failures))


if __name__=='__main__':main()
