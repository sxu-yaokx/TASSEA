import os
import copy
import numpy as np
#from parameter_parser import parameter_parser
import torch
from pathlib import Path
from collections import defaultdict
from lib_utils.utils import fix_seed,result_printer,mean_std_metrics
from lib_utils.train_agent import Trainer
from lib_utils.eval_agent import Evaluator
from lib_models.HNN import HCHA,HyperGCN,HNHN,SetGNN,UniGNN,UniGCNII,LEGCN,HyperND,EquivSetGNN,\
                            PlainUnigencoder,HJRL,SheafHyperGNN,EHNN,TMPHN,PhenomNN,PhenomNNS,DPHGNN,TFHNN,PlainMLP,HyperGT,CEGCN,CEGAT

from lib_dataset.data_perturbation import perturbation
from lib_dataset.edge_loaders import generate_edge_loaders,generate_split_hyperedges,generate_ind_split_hyperedges
from lib_dataset.hg_loaders import generate_split_hypergraphs,generate_hg_loaders
from lib_utils.aggregator import EdgePredictor,MeanAggregator,MaxminAggregator,MaxAggregator,HyperGPredictor
from lib_utils.metrics import aggr_metrics,avg_result_printer_edge
from lib_utils.experiment_recorder import ExperimentRecorder

class ExpAgent:
    
    def __init__(self,args,**kwargs):
        """
        Overall pipline for different kinds of models
        """
        self.args = args
        self.device=args.device
        self.trainer=Trainer(args)
        self.evaluator=Evaluator(args)
        self.train_times = []
        self.recorder = ExperimentRecorder(args)

    def _save_node_logits(self, model, data, masks, seed, result):
        """Optionally persist detached logits for uncertainty audits."""
        output_dir = getattr(self.args, "save_logits_dir", None)
        if not output_dir:
            return None
        model.eval()
        with torch.no_grad():
            output = model(data)
            logits = output[0] if isinstance(output, (tuple, list)) else output
        target = Path(output_dir).expanduser().resolve() / str(self.args.dname)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"seed-{seed}.pt"
        payload = {
            "schema_version": 1,
            "dataset": self.args.dname,
            "seed": int(seed),
            "logits": logits.detach().float().cpu(),
            "masks": {name: mask.detach().cpu() for name, mask in masks.items()},
            "metrics": result,
        }
        torch.save(payload, path)
        print(f"[logit-audit] saved {path} shape={tuple(payload['logits'].shape)}", flush=True)
        return path

    def edge_pred_train_eval(self,data):
        
        metrics_dict = {'train':defaultdict(list),'val':defaultdict(list),'test':defaultdict(list)}
        
        for seed in range(self.args.seed_offset, self.args.seed_offset + self.args.num_seeds):
            
            fix_seed(seed) 
            
            dir_path = f"{self.args.edge_save_dir}{self.args.edge_split_mode}/{self.args.dname}/"
            
            if self.args.edge_split_mode == 'ind':

                file_path = dir_path+f"split_{seed}.pt"
                if not os.path.exists(file_path):
                    os.makedirs(dir_path, exist_ok=True)
                    generate_ind_split_hyperedges(data,self.args,seed)

            elif self.args.edge_split_mode == 'trand':
                
                file_path = dir_path+f"split_{seed}.pt"
                if not os.path.exists(file_path):
                    os.makedirs(dir_path, exist_ok=True)
                    generate_split_hyperedges(data,self.args,seed)

            else:

                raise NotImplementedError
                
            data_dict = torch.load(file_path, weights_only=False)
            batch_loaders = generate_edge_loaders(data_dict,self.args)
            
            self.args.embedding_mode = True 
            encoder = parse_model(self.args,data) 
            
            if self.args.aggr_mode=='maxmin':
                aggregator = MaxminAggregator(self.args) 
            elif self.args.aggr_mode=='mean':
                aggregator = MeanAggregator(self.args) 
            elif self.args.aggr_mode=='max':
                aggregator = MaxAggregator(self.args) 
            
            model = EdgePredictor(encoder,aggregator,self.args)
            if self.args.method == 'TMPHN':
                model.aggregator = model.aggregator.to(self.args.device)
            else:
                model = model.to(self.args.device)
            
            model = self.trainer.training(model,data,self.args,seed_split=batch_loaders,task_type='edge_pred')

            if self.args.eval_verbose:
                print(f'------------------------------[Seed {seed}]-----------------------------------')
                result=self.evaluator.evaluate(model,data,seed_split=batch_loaders,task_type='edge_pred',verbose=True)
                metrics_dict = aggr_metrics(metrics_dict,result) 
                print(f'------------------------------------------------------------------------------')
            else:
                result=self.evaluator.evaluate(model,data,seed_split=batch_loaders,task_type='edge_pred',verbose=True)
                metrics_dict = aggr_metrics(metrics_dict,result) 

        print(f'---------------------------------[Final]--------------------------------------')
        avg_result_printer_edge(metrics_dict)
        print(f'------------------------------------------------------------------------------')

    def node_cls_train_eval(self,data):
        
        metrics_dict=defaultdict(list)

        for seed in range(self.args.seed_offset, self.args.seed_offset + self.args.num_seeds):
            existing = next((row for row in self.recorder.seed_records if row['seed'] == seed), None)
            if existing is not None:
                self.train_times.append(existing['train_time_seconds'])
                for metric, splits in existing['metrics'].items():
                    metrics_dict[metric].append([splits['train'], splits['val'], splits['test']])
                print(f'[resume-seed] seed {seed} already complete; skipping training', flush=True)
                continue
            
            fix_seed(seed) 
            
            masks=data.generate_random_split(train_ratio=self.args.train_prop,val_ratio=self.args.valid_prop,seed=seed)

            if self.args.is_perturbed:
                if self.args.pert_mode in ['spar_label','flip_label']:
                    if self.args.pert_mode == 'spar_label':
                        masks = perturbation(data,mode=self.args.pert_mode,p=self.args.pert_p,masks=masks)
                    elif self.args.pert_mode == 'flip_label':
                        data = perturbation(data,mode=self.args.pert_mode,p=self.args.pert_p,masks=masks)
                    else:
                        raise ValueError('Unimplemented perturbation mode for label robustness')

            model = parse_model(self.args,data)
            model = model.to(self.args.device)

            self.args._epoch_checkpoint_seed = seed
            self.args._epoch_checkpoint_config = self.recorder.manifest.get('config', {})

            self.trainer.training(model,data,self.args,seed_split=masks,task_type='node_cls')
            
            self.train_times.append(self.trainer.train_time)

            # Evasion Attack
            if self.args.is_perturbed and not self.args.is_poison:
                test_data = data.evasion_data
            else:
                test_data = data

            if self.args.eval_verbose:
                print(f'------------------------------[Seed {seed}]-----------------------------------')
                result=self.evaluator.evaluate(model,test_data,seed_split=masks,task_type='node_cls',verbose=True)
                print(f'------------------------------------------------------------------------------')
            else:
                result=self.evaluator.evaluate(model,test_data,seed_split=masks,task_type='node_cls',verbose=False)

            self._save_node_logits(model, test_data, masks, seed, result)

            for m in result:
                metrics_dict[m].append(result[m])
            self.recorder.record_seed(
                seed=seed,
                masks=masks,
                result=result,
                train_time=self.trainer.train_time,
            )
            
        print(f'---------------------------------[Final]--------------------------------------')
        self.test_dict = defaultdict(list) 
        for m in metrics_dict:
            result_printer(metrics_dict[m],m)
            metrics_mean, metrics_std = mean_std_metrics(metrics_dict[m])
            self.test_dict[m].extend([metrics_mean[-1],metrics_std[-1]])
        print(f'Avg Training Time: {np.mean(self.train_times):2f}')
        print(f'------------------------------------------------------------------------------')

    def hg_cls_train_eval(self,data):
        
        metrics_dict=defaultdict(list)
        
        for seed in range(self.args.seed_offset, self.args.seed_offset + self.args.num_seeds):
            
            fix_seed(seed) 
            
            train_set,val_set,test_set = generate_split_hypergraphs(data,self.args.train_prop,self.args.valid_prop,seed)
            batch_loaders = generate_hg_loaders(train_set,val_set,test_set,self.args)
            
            self.args.embedding_mode = True 
            encoder = parse_model(self.args,data)

            model = HyperGPredictor(encoder,data.num_classes,self.args)
            if self.args.method == 'TMPHN':
                model.classifer = model.aggregator.to(self.args.device)
            else:
                model = model.to(self.args.device)
                     
            model = self.trainer.training(model,data,self.args,seed_split=batch_loaders,task_type='hg_cls')
            
            if self.args.eval_verbose:
                print(f'------------------------------[Seed {seed}]-----------------------------------')
                result=self.evaluator.evaluate(model,data,seed_split=batch_loaders,task_type='hg_cls',verbose=True)
                print(f'------------------------------------------------------------------------------')
            else:
                result=self.evaluator.evaluate(model,data,seed_split=batch_loaders,task_type='hg_cls',verbose=False)

            for m in result:
                metrics_dict[m].append(result[m])

        print(f'---------------------------------[Final]--------------------------------------')
        for m in metrics_dict:
            result_printer(metrics_dict[m],m)
        print(f'------------------------------------------------------------------------------')
        
    def running(self,task_type,data):
        
        if task_type == 'node_cls':
            self.recorder.start(data, task_type)
            try:
                self.node_cls_train_eval(data)
            except Exception as exc:
                self.recorder.finalize(status='failed', error=f'{type(exc).__name__}: {exc}')
                raise
            else:
                self.recorder.finalize(status='complete')
        elif task_type == 'edge_pred':
            self.edge_pred_train_eval(data)
        elif task_type == 'hg_cls':
            self.hg_cls_train_eval(data)
        else:
            raise NotImplementedError

def parse_model(args, data):
    
    if args.embedding_mode:
        num_targets=args.embedding_hidden
    else:
        num_targets=data.num_classes
    
    # --------- Hypergraph Semi-supervised Models --------------------
    
    if args.method == 'AllSetformer':
        if args.LearnMask:
            model = SetGNN(data.num_features, num_targets, args, data.norm)
        else:
            model = SetGNN(data.num_features, num_targets, args)
    elif args.method == 'AllDeepSets':
        args.PMA = False 
        args.aggregate = 'add'
        if args.LearnMask:
            model = SetGNN(data.num_features, num_targets, args, data.norm)
        else:
            model = SetGNN(data.num_features, num_targets, args)
    elif args.method in ['HGNN','HCHA']:
        model = HCHA(data.num_features, num_targets, args)
    elif args.method == 'HNHN':
        model = HNHN(data.num_features, num_targets, args)
    elif args.method in ['UniGIN']:
        model = UniGNN(data.num_features, num_targets, args)
    elif args.method == 'UniGCNII':
        model = UniGCNII(data.num_features, num_targets, args)
    elif args.method == 'HyperGCN':
        model = HyperGCN(data.num_features, num_targets, args)
    elif args.method == 'LEGCN':
        model = LEGCN(data.num_features, num_targets, args)
    elif args.method == 'HJRL':
        model = HJRL(data.num_features, num_targets, args)
    elif args.method == 'HyperND':
        model = HyperND(data.num_features, num_targets, args)
    elif args.method == 'EDHNN':
        model = EquivSetGNN(data.num_features, num_targets, args)
    elif args.method == 'SheafHyperGNN':
        model = SheafHyperGNN(data.num_features,num_targets,args)
    elif args.method == 'EHNN':
        model = EHNN(data.num_features,num_targets,args,data.ehnn_cache)
    elif args.method == 'TMPHN':
        model = TMPHN(data.num_features,num_targets,data.x,data.neig_dict,args)
    elif args.method == 'PhenomNNS':
        model = PhenomNNS(data.num_features,num_targets,args)
    elif args.method == 'PhenomNN':
        model = PhenomNN(data.num_features,num_targets,args)
    elif args.method == 'DPHGNN':
        model = DPHGNN(data.num_features,num_targets,args)
    elif args.method == 'PlainUnigencoder':
        model = PlainUnigencoder(data.num_features, num_targets, args)
    elif args.method == 'TFHNN':
        model = TFHNN(data.num_features,num_targets,args)
    elif args.method == 'MLP':
        model = PlainMLP(data.num_features,num_targets,args)
    elif args.method == 'HyperGT':
        model = HyperGT(data.num_features,num_targets,args)
    elif args.method == 'CEGCN':
        model = CEGCN(data.num_features,num_targets,args)
    elif args.method == 'CEGAT':
        model = CEGAT(data.num_features,num_targets,args)
    else:
        raise ValueError('Unimplemented model')

    if getattr(args, "unified_arm", "raw") != "raw":
        from llmHG.unified_aux import UnifiedBackbone, attach_tmphn_lookup

        if args.method == 'TMPHN':
            attach_tmphn_lookup(model)
        model = UnifiedBackbone(model, data, args.method)
    return model
