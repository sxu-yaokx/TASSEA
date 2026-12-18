"""Instrument a separate training process without changing the training implementation."""

import json
from pathlib import Path
import runpy
import statistics
import sys
import time

import torch

from research.unified_aux_20261017.api_client import ROOT,atomic_json


def main() -> None:
    target=Path(sys.argv[1]);sys.argv=['llmHG.train_task',*sys.argv[2:]]
    device=sys.argv[sys.argv.index('--device')+1]
    torch.set_num_threads(1);torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device)
    sys.path.insert(0,str(ROOT/'dhgbench'))
    from lib_utils.train_agent import Trainer
    original=Trainer.training
    inference=[];parameter_counts=[]
    def wrapped(self,model,*args,**kwargs):
        parameter_counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
        events=[]
        def before(module,inputs):
            if not module.training and not torch.is_grad_enabled():
                event=torch.cuda.Event(enable_timing=True);event.record();events.append(event)
        def after(module,inputs,output):
            if not module.training and not torch.is_grad_enabled() and events:
                end=torch.cuda.Event(enable_timing=True);end.record();end.synchronize()
                inference.append(events.pop().elapsed_time(end))
        hooks=[model.register_forward_pre_hook(before),model.register_forward_hook(after)]
        try:return original(self,model,*args,**kwargs)
        finally:
            for hook in hooks:hook.remove()
    Trainer.training=wrapped
    started=time.monotonic();status='failed'
    try:
        runpy.run_module('llmHG.train_task',run_name='__main__')
        if len(inference)<2:raise RuntimeError('Not enough no-grad model forwards to measure inference')
        status='complete'
    finally:
        atomic_json(target,dict(status=status,device=device,wall_seconds=time.monotonic()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),trainable_parameters=parameter_counts,
            inference_forward_ms=inference,inference_samples=len(inference),
            median_inference_ms=statistics.median(inference) if inference else None,
            median_after_warmup_ms=statistics.median(inference[1:]) if len(inference)>1 else None,
            measurement='CUDA events during no-grad eval forwards; includes whole-graph model computation, excludes metric calculation; warm-up sample retained in raw list'))


if __name__=='__main__':main()
