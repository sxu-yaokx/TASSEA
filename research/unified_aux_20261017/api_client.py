"""Workspace-scoped, content-addressed API calls with usage and no stored keys."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from research.unified_aux_20261017.project_config import EMBED_MODEL, OUTPUT, ROOT, CHAT_MODELS

BASE_URL = os.environ.get('DASHSCOPE_BASE_URL')
LOCK = threading.Lock()
CLIENTS = threading.local()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def request(kind: str, model: str, payload: dict) -> dict:
    try:
        from openai import OpenAI, APIStatusError, APIConnectionError
    except ImportError as exc:
        raise RuntimeError('Install requirements-api.txt to make hosted API requests') from exc
    if model not in (*CHAT_MODELS, EMBED_MODEL):
        raise ValueError(f'Model not authorized for this new API campaign: {model}')
    signature = dict(kind=kind, model=model, base_url=BASE_URL, payload=payload)
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    target = OUTPUT / 'api_cache' / model / f'{digest}.json'
    if target.is_file():
        return json.loads(target.read_text(encoding='utf-8'))
    if not BASE_URL:
        raise RuntimeError('DASHSCOPE_BASE_URL missing')
    key = os.environ.get('DASHSCOPE_API_KEY')
    if not key:
        raise RuntimeError('DASHSCOPE_API_KEY missing')
    client = getattr(CLIENTS, 'client', None)
    if client is None:
        client = OpenAI(api_key=key, base_url=BASE_URL, timeout=90, max_retries=0)
        CLIENTS.client = client
    started = time.monotonic()
    for attempt in range(3):
        try:
            response = (client.embeddings.create(model=model, **payload) if kind == 'embedding'
                        else client.chat.completions.create(model=model, **payload))
            value = dict(signature=signature, request_sha256=digest, response=response.model_dump(),
                         seconds=time.monotonic()-started, attempts=attempt+1)
            atomic_json(target, value)
            with LOCK:
                usage = OUTPUT / 'api_usage.jsonl'
                usage.parent.mkdir(parents=True, exist_ok=True)
                with usage.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(model=model, kind=kind, request_sha256=digest,
                        usage=value['response'].get('usage'), seconds=value['seconds'], cache=str(target)))+'\n')
            return value
        except (APIStatusError, APIConnectionError) as exc:
            safe = str(exc).replace(key, '[redacted]')
            status = getattr(exc, 'status_code', None)
            with LOCK:
                usage = OUTPUT / 'api_errors.jsonl'
                usage.parent.mkdir(parents=True, exist_ok=True)
                with usage.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(model=model, kind=kind, request_sha256=digest,
                                                 status=status, error=safe, attempt=attempt+1))+'\n')
            retryable = isinstance(exc, APIConnectionError) or status in (429, 500, 502, 503, 504)
            if not retryable or attempt == 2:
                raise RuntimeError(f'{model}: {status or type(exc).__name__}: {safe}') from None
            time.sleep(2 ** attempt)
    raise RuntimeError('API retry budget exhausted')


def chat(model: str, prompt: str, max_tokens: int = 512) -> dict:
    return request('chat', model, dict(messages=[
        {'role':'system','content':'You are a helpful assistant in graph learning and graph theory.'},
        {'role':'user','content':prompt}], max_completion_tokens=max_tokens,
        temperature=0, extra_body={'enable_thinking':False}))


def embeddings(texts: list[str], dim: int = 512) -> dict:
    if len(texts) > 20:
        raise ValueError('Cloud embedding API accepts at most 20 texts per request')
    return request('embedding', EMBED_MODEL, dict(input=texts, dimensions=dim, encoding_format='float'))


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor
    def probe(model: str) -> dict:
        try:
            result = embeddings(['Hypergraph structural prototype.']) if model == EMBED_MODEL else chat(model, 'Reply only OK.', 32)
            response = result['response']
            if model == EMBED_MODEL:
                shape = [len(response['data']), len(response['data'][0]['embedding'])]
                assert shape == [1, 512]
                return dict(model=model, status='ok', shape=shape, usage=response.get('usage'))
            return dict(model=model, status='ok', returned_model=response.get('model'), usage=response.get('usage'))
        except Exception as exc:
            return dict(model=model, status='failed', error=str(exc))
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(probe, (*CHAT_MODELS, EMBED_MODEL)))
    atomic_json(OUTPUT / 'api_preflight.json', dict(base_url=BASE_URL, models=rows))
    print(json.dumps(rows, ensure_ascii=True))


if __name__ == '__main__':
    main()
