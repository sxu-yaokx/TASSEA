"""Persist exact node-training state across process or system interruptions."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch

from lib_utils.experiment_recorder import hash_split, sha256_file


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


class EpochCheckpoint:
    def __init__(self, args, masks):
        self.path = None
        self.elapsed = 0.
        self.device = torch.device(args.device)
        self.total_epochs = args.epochs
        if os.environ.get('DHGBENCH_EPOCH_CHECKPOINT') != '1' or not getattr(args, 'results_dir', None):
            return
        seed = args._epoch_checkpoint_seed
        folder = Path(args.results_dir) / 'epoch_checkpoints'
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f'seed-{seed}.pt'
        config = {key: value for key, value in args._epoch_checkpoint_config.items() if key != 'device'}
        root = Path(__file__).resolve().parents[2]
        files = sorted((root / 'dhgbench/lib_models/HNN').glob('*.py'))
        files += [Path(__file__).resolve(), root/'dhgbench/lib_utils/train_agent.py',
                  root/'dhgbench/lib_utils/exp_agent.py', root/'dhgbench/lib_models/HNN/preprocessing.py',
                  root/'llmHG/unified_aux.py']
        code = {str(path.relative_to(root)): sha256_file(path) for path in files}
        fingerprint = dict(config=config, code=code, split_sha256=hash_split(masks), seed=seed)
        self.signature = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()

    def restore(self, model, optimizer) -> int:
        if self.path is None or not self.path.is_file():
            return 0
        try:
            saved = torch.load(self.path, map_location='cpu', weights_only=False)
            if saved['signature'] != self.signature:
                raise ValueError('Checkpoint config, split or code changed')
            current = model.state_dict()
            if saved['model'].keys() != current.keys() or any(saved['model'][key].shape != value.shape for key, value in current.items()):
                raise ValueError('Checkpoint parameter shapes changed')
            if not 0 <= int(saved['epoch']) <= self.total_epochs:
                raise ValueError('Invalid completed epoch count')
        except (OSError, KeyError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            preserved = self.path.with_name(self.path.name + f'.unusable-{time.time_ns()}')
            self.path.rename(preserved)
            print(f'[resume-epoch] preserved unusable checkpoint: {preserved}: {exc}', flush=True)
            return 0
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], self.device)
        self.elapsed = saved['elapsed']
        print(f"[resume-epoch] {self.path}: completed {saved['epoch']} epochs", flush=True)
        return int(saved['epoch'])

    def save(self, epoch, model, optimizer, elapsed) -> None:
        if self.path is None:
            return
        saved = dict(signature=self.signature, epoch=epoch, elapsed=elapsed,
                     model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                     torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                     python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state(self.device).cpu() if self.device.type == 'cuda' else None)
        temporary = self.path.with_suffix('.pt.tmp')
        torch.save(saved, temporary)
        temporary.replace(self.path)
