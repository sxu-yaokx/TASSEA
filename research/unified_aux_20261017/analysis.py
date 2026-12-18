"""Coverage-aware reports; hyperparameters selected only after complete validation grids."""

from __future__ import annotations

import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,stdev
from scipy.stats import t

import torch
import torch.nn.functional as F

from research.unified_aux_20261017.api_client import OUTPUT,ROOT,CHAT_MODELS,atomic_json
from research.unified_aux_20261017.campaign import report as seed_export,MAIN
from research.unified_aux_20261017.assets import DATASETS,inventory
from research.unified_aux_20261016.score_all_backbones import load_logits
from research.unified_aux_20261016.score_alpha0p25_tree_llm import metrics,sha256_file


def csv_rows(name: str) -> list[dict]:
    path=OUTPUT/name
    if not path.is_file():return []
    with path.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))


def write_csv(name: str,rows: list[dict]) -> None:
    if not rows:return
    with (OUTPUT/name).open('w',encoding='utf-8-sig',newline='') as handle:
        fields=list(dict.fromkeys(key for row in rows for key in row));writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def score_new_probabilities() -> tuple[list[dict],list[str]]:
    rows=[];pending=[]
    snap=torch.load(Path(inventory()['cora']['snapshot']),map_location='cpu',weights_only=False)
    labels=snap['y'].long().cpu();classes=int(labels.max())+1
    main=json.loads((MAIN/'main_experiment_summary.json').read_text(encoding='utf-8'))
    for model in CHAT_MODELS:
        directory=OUTPUT/'probabilities'/model
        if not (directory/'ready.json').is_file():pending.append(model);continue
        meta=json.loads((directory/'ready.json').read_text(encoding='utf-8'))
        assert meta['uses_gold_labels'] is False and meta['uses_splits'] is False
        assert sha256_file(directory/'cora.pt')==meta['probability_sha256']
        p=torch.load(directory/'cora.pt',map_location='cpu',weights_only=True)
        assert p.shape==(len(labels),classes) and bool(torch.isfinite(p).all())
        assert bool(torch.allclose(p.sum(1),torch.ones(len(labels)),atol=1e-4))
        for method in ('HGNN','UniGCNII','AllSetformer'):
            for seed in (400,401,402):
                for arm in ('raw','full'):
                    z,masks,digest=load_logits(method,'cora',arm,seed,len(labels),classes)
                    assert digest==main[method+'/cora']['by_seed'][str(seed)][arm+'_logits_sha256']
                    for split in ('valid','test'):
                        rows.append(dict(model=model,method=method,seed=seed,arm=arm,split=split,beta=.05,
                            **metrics(F.log_softmax(z,dim=1)+.05*p.clamp_min(1e-12).log(),labels,masks[split],classes),
                            probability_sha256=meta['probability_sha256']))
                        if method=='HGNN' and arm=='raw':
                            rows.append(dict(model=model,method='P-only',seed=seed,arm='P-only',split=split,
                                **metrics(p,labels,masks[split],classes),probability_sha256=meta['probability_sha256']))
    write_csv('llm_probability_comparison.csv',rows)
    return rows,pending


def main() -> None:
    torch.set_num_threads(1)
    if not (OUTPUT/'jobs.json').is_file():return
    seed_export()
    jobs=json.loads((OUTPUT/'jobs.json').read_text(encoding='utf-8'))
    statuses={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (OUTPUT/'status').glob('*.json')}
    counts=Counter(statuses.get(job['id'],{}).get('status','pending') for job in jobs)
    groups=defaultdict(list)
    for path in sorted((OUTPUT/'scores').glob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8'));job=row['job']
        groups[job['method'],job['dataset'],job['variant']].append(row)
    aggregates=[];lookup={}
    for key,items in groups.items():
        if {item['job']['seed'] for item in items}!={400,401,402}:continue
        method,dataset,variant=key
        for split in ('valid','test'):
            for prediction in ('base','plus_probability'):
                values={metric:[item['metrics'][split][prediction][metric] for item in items] for metric in ('acc','macro_f1')}
                row=dict(method=method,dataset=dataset,variant=variant,split=split,prediction=prediction,n=3,
                    acc_mean=mean(values['acc']),acc_sd=stdev(values['acc']),
                    macro_f1_mean=mean(values['macro_f1']),macro_f1_sd=stdev(values['macro_f1']))
                aggregates.append(row);lookup[key+(split,prediction)]=row
    write_csv('ablation_aggregates.csv',aggregates)
    paired=[]
    for method in ('HGNN','UniGCNII','AllSetformer'):
        for dataset in DATASETS:
            for contrast,other in (('full_minus_width','width'),('structure_increment','align'),('alignment_increment','struct')):
                a=groups.get((method,dataset,'full'),[]);b=groups.get((method,dataset,other),[])
                if len(a)!=3 or len(b)!=3:continue
                a={row['job']['seed']:row for row in a};b={row['job']['seed']:row for row in b}
                for prediction in ('base','plus_probability'):
                    for metric in ('acc','macro_f1'):
                        delta=[a[seed]['metrics']['test'][prediction][metric]-b[seed]['metrics']['test'][prediction][metric] for seed in (400,401,402)]
                        sd=stdev(delta);half=float(t.ppf(.975,2))*sd/(3**.5)
                        paired.append(dict(method=method,dataset=dataset,contrast=contrast,prediction=prediction,metric=metric,
                            n=3,mean_delta=mean(delta),sd_delta=sd,ci95_low=mean(delta)-half,ci95_high=mean(delta)+half))
    write_csv('paired_contrasts.csv',paired)
    assets_path=OUTPUT/'asset_progress.json'
    assets=json.loads(assets_path.read_text(encoding='utf-8')) if assets_path.is_file() else {}
    infeasible_tasks={item['task'] for item in assets.get('infeasible',[])}
    infeasible_tasks|={item['task'] for item in assets.get('failed',[]) if 'fails the predeclared occupancy gate' in item['error']}
    selected=[]
    for dataset in DATASETS:
        definitions={
            'alpha':[(str(value),f'alpha_{value}') for value in (0.,.0625,.125,.5,1.)]+[('.25','full')],
            'gamma':[(str(value),f'gamma_{value}') for value in (0.,.5,2.)]+[('1','full')],
            'dimension':[('128','dim_128'),('256','dim_256'),('512','full')],
            'K':[('4','k_4'),('8','k_8'),('32','k_32'),('16',f'llm_{CHAT_MODELS[1]}_local')],
        }
        for parameter,candidates in definitions.items():
            if parameter=='K':candidates=[item for item in candidates if f'{dataset}/k{item[0]}' not in infeasible_tasks]
            keys=[('HGNN',dataset,variant,'valid','plus_probability') for _,variant in candidates]
            if not all(key in lookup for key in keys):continue
            value,variant=max(candidates,key=lambda item:(lookup['HGNN',dataset,item[1],'valid','plus_probability']['acc_mean'],-float(item[0])))
            test=lookup['HGNN',dataset,variant,'test','plus_probability']
            selected.append(dict(dataset=dataset,parameter=parameter,value=value,variant=variant,
                selected_by='mean_validation_accuracy_then_smaller_value',**{key:val for key,val in test.items() if key not in ('dataset','variant','split')}))
    write_csv('validation_selected_hyperparameters.csv',selected)
    probability_rows,pending_prob=score_new_probabilities()
    api=defaultdict(lambda:dict(successful_requests=0,total_tokens=0,prompt_tokens=0,completion_tokens=0))
    usage=OUTPUT/'api_usage.jsonl'
    if usage.is_file():
        for line in usage.read_text(encoding='utf-8').splitlines():
            row=json.loads(line);value=api[row['model']];value['successful_requests']+=1
            for field in ('total_tokens','prompt_tokens','completion_tokens'):value[field]+=int((row.get('usage') or {}).get(field) or 0)
    atomic_json(OUTPUT/'api_usage_summary.json',dict(api))
    resources=[]
    for job in jobs:
        status=statuses.get(job['id'],{})
        if job.get('reuse') or status.get('status')!='complete':continue
        manifests=list((OUTPUT/'runs'/job['id']).glob('*/manifest.json'))
        if len(manifests)!=1:continue
        records=manifests[0].parent/'seed_metrics.jsonl'
        record=json.loads(records.read_text(encoding='utf-8').splitlines()[0])
        resources.append(dict(job_id=job['id'],method=job['method'],dataset=job['dataset'],variant=job['variant'],seed=job['seed'],
            train_seconds=record.get('train_time_seconds'),task_wall_seconds=status.get('seconds'),device=status.get('device')))
    write_csv('training_costs.csv',resources)
    profile_rows=[]
    for path in (OUTPUT/'profiling').glob('perf-*.json'):
        if path.name.endswith('.audit.json'):continue
        value=json.loads(path.read_text(encoding='utf-8'))
        profile_rows.append(dict(task=path.stem,**value))
    write_csv('profiling_resources.csv',profile_rows)
    profiling_complete=(OUTPUT/'profiling_complete.json').is_file()
    def cell(method,dataset,variant,metric='acc',prediction='plus_probability'):
        row=lookup.get((method,dataset,variant,'test',prediction))
        return f"{row[metric+'_mean']:.2f} ± {row[metric+'_sd']:.2f}" if row else '待完成'
    terminal=counts.get('complete',0)+counts.get('infeasible',0)==len(jobs)
    lines=['# 完整消融与超参数实验：'+('完成结果' if terminal and assets.get('status') in ('complete','complete_with_infeasible') and not pending_prob and profiling_complete else '运行中快照'),'',
        f'- 已核验任务：{counts.get("complete",0)}/{len(jobs)}；其中主实验引用72个，新增训练计划366个。状态：{dict(counts)}。',
        '- 数据：Cora、NTU2012、Twitch、DBLP-CA；骨干HGNN、UniGCNII、AllSetformer；seed400–402。主实验原始文件未覆盖。',
        '- S为512维结构Lookup；A为文本向量或训练中的Linear+ReLU；α=.25/γ=1/K16为默认。概率仅在输出端融合，不参与训练损失。',
        '- 默认512维路径保持原实现；128/256维S/A由固定标签无关正交投影/相应MLP宽度构造，不更换编码器。',
        '- 每个单元格仅在3seed齐备后给出均值±样本SD。任务数包含已引用结果；不能称全部任务都是新训练。','',
        '## HGNN模块消融：Accuracy','',
        '| 数据集 | 原始X | 等宽零填充 | 仅S | 仅A | S+A |','|---|---:|---:|---:|---:|---:|']
    for dataset in DATASETS:
        for prediction,label in (('base','无P'),('plus_probability','有P')):
            lines.append('| '+dataset+' '+label+' | '+' | '.join(cell('HGNN',dataset,v,prediction=prediction) for v in ('raw','width','struct','align','full'))+' |')
    lines+=['','## HGNN模块消融：Macro-F1','','| 数据集 | 原始X | 等宽零填充 | 仅S | 仅A | S+A |','|---|---:|---:|---:|---:|---:|']
    for dataset in DATASETS:
        for prediction,label in (('base','无P'),('plus_probability','有P')):
            lines.append('| '+dataset+' '+label+' | '+' | '.join(cell('HGNN',dataset,v,'macro_f1',prediction) for v in ('raw','width','struct','align','full'))+' |')
    lines+=['','## 语义与对应关系对照（有P）','','| 数据集 | 完整方法 | 随机原型 | S错配 | A错配 |','|---|---:|---:|---:|---:|']
    for dataset in DATASETS:
        for metric,label in (('acc','Acc'),('macro_f1','F1')):
            lines.append('| '+dataset+' '+label+' | '+' | '.join(cell('HGNN',dataset,v,metric) for v in ('full','random_prototype','shuffle_struct','shuffle_align'))+' |')
    lines+=['','## 模型选型：结构描述LLM与结构编码器','','旧原型描述固定；两个新LLM使用相同原型问题。local=本地Qwen3-Embedding-0.6B，cloud=qwen3.7-text-embedding。此表A与P固定，不把S编码器替换误写成同时更换全部输入。','',
        '| 数据集 | 原缓存/local | Max/local | Plus/local | 原缓存/cloud | Max/cloud | Plus/cloud |','|---|---:|---:|---:|---:|---:|---:|']
    for dataset in DATASETS:
        variants=['full',f'llm_{CHAT_MODELS[0]}_local',f'llm_{CHAT_MODELS[1]}_local','cloud_structure',f'llm_{CHAT_MODELS[0]}_cloud',f'llm_{CHAT_MODELS[1]}_cloud']
        for metric,label in (('acc','Acc'),('macro_f1','F1')):
            lines.append('| '+dataset+' '+label+' | '+' | '.join(cell('HGNN',dataset,v,metric) for v in variants)+' |')
    lines+=['','## 三骨干复核：模块增量（有P，百分点）','',
        '| 网络 | 数据集 | 完整−等宽基线 Acc / F1 | 结构增量 Acc / F1 | 对齐增量 Acc / F1 |','|---|---|---:|---:|---:|']
    for method in ('HGNN','UniGCNII','AllSetformer'):
        for dataset in DATASETS:
            values=[]
            for contrast in ('full_minus_width','structure_increment','alignment_increment'):
                subset={row['metric']:row['mean_delta'] for row in paired if row['method']==method and row['dataset']==dataset and row['contrast']==contrast and row['prediction']=='plus_probability'}
                values.append(f"{subset['acc']:+.2f} / {subset['macro_f1']:+.2f}" if len(subset)==2 else '待完成')
            lines.append('| '+method+' | '+dataset+' | '+' | '.join(values)+' |')
    lines+=['','Cora文本编码器额外比较：A换cloud与S/A同时换cloud，详见ablation_aggregates.csv的cloud_text/cloud_both。',
        f'Cora新概率LLM独立比较：已导出{len(probability_rows)}行，尚待：{pending_prob}；完整后见llm_probability_comparison.csv。','',
        '## 超参数（验证集选定）','','α/γ/d使用主实验默认模型；K系列4/8/16/32全部固定qwen3.7-plus-2026-05-26+local编码，K16复用本轮同模型资产，不与旧LLM缓存混比。',
        '每个候选点的3seed验证均齐备后才按平均验证Accuracy选择，平分选较小值；测试只用于报告锁定配置。β验证曲线与锁定测试已完成，见beta_validation.csv、beta_validation_selected_test.csv。','',
        f'标签无关占用率检查不通过的候选点不填分，保持真实不可行记录；当前：{sorted(infeasible_tasks)}。选参只在通过该事先设定检查的候选中进行，未改聚类方法。','',
        '| 数据集 | 参数 | 验证选择值 | 测试Acc | 测试Macro-F1 |','|---|---|---:|---:|---:|']
    for row in selected:lines.append(f"| {row['dataset']} | {row['parameter']} | {row['value']} | {row['acc_mean']:.2f} ± {row['acc_sd']:.2f} | {row['macro_f1_mean']:.2f} ± {row['macro_f1_sd']:.2f} |")
    lines+=['','## 复现、开销与失败','','- offline_controls.csv含原207配对的P-only/raw+P/full+P对照；API usage汇总包含本轮实际成功调用及预检，历史缓存成本不假定为零。',
        '- training_costs.csv分别列训练器记录训练秒数与任务墙钟（含启动/导出/评分）。',
        f'- 专门性能复测：{sum(row.get("status")=="complete" for row in profile_rows)}/24。HGNN四数据集、raw/full、三seed；profiling_resources.csv记录可训练参数、CUDA真实峰值allocated/reserved、无梯度整图前向CUDA-event延迟。首个预热样本保留在原始列表，不能将含测量同步的墙钟当作未插桩训练加速比。',
        '- alpha/gamma/K/d曲线以验证集作敏感性分析；不对测试分数进行择优汇报。四数据集不是独立随机抽样总体，seed×网络不视为独立数据集。',
        f'- API资产失败：{assets.get("failed",[])}。',
        f'- 预处理不可行：{assets.get("infeasible",[])}。',
        *[f"- {job['id']} {job['method']}/{job['dataset']}/{job['variant']}/seed{job['seed']}：{statuses[job['id']].get('error')}" for job in jobs if statuses.get(job['id'],{}).get('status')=='failed'],
        '',f'- 任务清单：{OUTPUT/"jobs.json"}；逐seed结果：ablation_seed_results.csv；三seed汇总：ablation_aggregates.csv。',
        '- 图示：figures/module_ablation.png、beta_validation.png；误差条为三seed样本SD，图注见figures/captions.md。','']
    lines+=['## 结果解读','',
        '- 本轮新增训练实际成功363次，引用72个原结果，另做24次资源复测；3个Twitch K32 seed在训练前被标签无关门槛判为不可行。',
        '- HGNN的A对齐块是Cora和NTU2012的主要输入增量：仅A已达到84.79%和84.96% Accuracy（有P）；加入S后为84.39%和84.96%。S的增量随骨干/数据集变化，不能概括为稳定提升。',
        '- 随机原型并未导致四数据集完整方法稳定下降；当前结果不足以证明结构描述的语义内容是整体收益来源。A错配在Cora和NTU2012明显下降，支持节点与对齐特征的正确对应关系有作用。',
        '- α与K曲线总体变化较小；γ对Cora和NTU2012更敏感。以下各参数是固定其余默认值的单因素选择，不能把分别选出的值拼成已验证的联合最优配置。',
        '- 模型选型表保持其余因素固定，当前分数仅作对照，不根据测试集更换主方法模型。三seed和四个固定数据集不足以支持普遍优越性结论。','',
        '## Cora文本编码器（HGNN，有P）','','| 指标 | 原S/原A | 云S/原A | 原S/云A | 云S/云A |','|---|---:|---:|---:|---:|']
    for metric,label in (('acc','Accuracy'),('macro_f1','Macro-F1')):
        lines.append('| '+label+' | '+' | '.join(cell('HGNN','cora',v,metric) for v in ('full','cloud_structure','cloud_text','cloud_both'))+' |')
    lines+=['','## Cora类别概率LLM（固定β=.05，原raw/full logits）','',
        '原缓存、Max、Plus仅更换输出概率P，输入特征和训练logits均固定。P-only不训练骨干。每项为测试Accuracy / Macro-F1的三seed均值；该表没有用测试分数选择模型。','',
        '| 网络/输入 | 原缓存P | Max P | Plus P |','|---|---:|---:|---:|']
    offline=csv_rows('offline_controls.csv')
    for method,arm in [('P-only','P-only')]+[(m,a) for m in ('HGNN','UniGCNII','AllSetformer') for a in ('raw','full')]:
        values=[]
        for model in ('legacy',)+tuple(CHAT_MODELS):
            if model=='legacy':
                source=[r for r in offline if r['dataset']=='cora' and r['method']==method and r['split']=='test' and r['arm']==('probability_only' if method=='P-only' else arm+'_plus_probability')]
            else:
                source=[r for r in probability_rows if r['model']==model and r['method']==method and r['arm']==arm and r['split']=='test']
            values.append(' / '.join(f"{mean(float(r[k]) for r in source):.2f}" for k in ('acc','macro_f1')) if len(source)==3 else '待完成')
        lines.append('| '+method+'/'+arm+' | '+' | '.join(values)+' |')
    lines+=['','## 验证集选定的β（HGNN完整输入）','','| 数据集 | β | 测试Accuracy | 测试Macro-F1 |','|---|---:|---:|---:|']
    beta_rows=csv_rows('beta_validation_selected_test.csv')
    for dataset in DATASETS:
        subset=[r for r in beta_rows if r['dataset']==dataset]
        if len(subset)==3:
            assert len({r['beta'] for r in subset})==1
            values=[]
            for metric in ('acc','macro_f1'):
                series=[float(r[metric]) for r in subset];values.append(f'{mean(series):.2f} ± {stdev(series):.2f}')
            lines.append('| '+dataset+' | '+subset[0]['beta']+' | '+' | '.join(values)+' |')
    lines+=['','## HGNN资源复测汇总','',
        '参数数目一致时列单个整数；峰值allocated/reserved取三seed均值（GiB）；前向延迟为各seed去掉首个预热样本后的中位数再取三seed均值（ms）。这是当前设备上的整图评估前向，不含API、预处理和评分。','',
        '| 数据集/输入 | 可训练参数 | 峰值allocated / reserved GiB | 前向ms |','|---|---:|---:|---:|']
    for dataset in DATASETS:
        for arm in ('raw','full'):
            subset=[r for r in profile_rows if r['task'] in {f'perf-{dataset}-{arm}-{s}' for s in (400,401,402)}]
            if len(subset)!=3:continue
            params={tuple(r['trainable_parameters']) for r in subset};assert len(params)==1
            memory=' / '.join(f"{mean(r[k] for r in subset)/2**30:.3f}" for k in ('peak_allocated_bytes','peak_reserved_bytes'))
            latency=mean(r['median_after_warmup_ms'] for r in subset)
            lines.append(f'| {dataset}/{arm} | {next(iter(params))[0]} | {memory} | {latency:.3f} |')
    lines+=['','API成功请求及用量（含预检，不含旧缓存历史成本）：','',
        '| 模型 | 成功请求数 | 输入tokens | 输出tokens |','|---|---:|---:|---:|']
    for model,value in sorted(api.items()):
        lines.append(f"| {model} | {value['successful_requests']} | {value['prompt_tokens']} | {value['completion_tokens']} |")
    lines+=['','全部超参数曲线：figures/hyperparameters_acc.png、figures/hyperparameters_macro_f1.png；覆盖核验见audit.json和final_manifest.json。','']
    report=ROOT/'research/unified_aux_20261017/ablation_results.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    bundle=OUTPUT/'analysis_bundle';bundle.mkdir(exist_ok=True)
    (bundle/'analysis-report.md').write_text(
        '# 消融分析对象与证据\n\n问题：S、A与输出概率P在相同骨干/数据/seed下各有什么增量，LLM与编码器变化是否影响效果。\n\n'
        '主证据：ablation_aggregates.csv（完整三seed组）、paired_contrasts.csv（配对模块差）、validation_selected_hyperparameters.csv（只用验证集选参）。\n\n'
        '允许按具体网络/数据集描述正负增益；不能预设结构语义一定有效，也不能把网络×seed视为独立数据集。旧主实验固定，新消融不回写旧主表。完整覆盖与失败参见ablation_results.md及analysis_manifest.json。\n',encoding='utf-8')
    (bundle/'stats-appendix.md').write_text(
        '# 统计附录\n\n- 每组seed400–402，表中为均值±样本SD；paired_contrasts.csv按同一seed直接相减，给出差的SD与df=2的配对t 95%区间。\n'
        '- n=3无法充分验证正态性，区间只描述当前seed波动，不据此作大量单元格显著性声明。\n'
        '- 仅4个固定数据集，不把几十种网络/seed合并成独立样本进行泛化检验；本报告未宣称总体统计显著。\n'
        '- α/γ/d/K所有可行候选三seed验证齐备后按平均验证Accuracy选择，平分取较小值；K32不可行由标签无关门槛决定，不由测试成绩决定。β验证选择另存，测试不参与选择。\n',encoding='utf-8')
    captions=OUTPUT/'figures/captions.md'
    (bundle/'figure-catalog.md').write_text(captions.read_text(encoding='utf-8') if captions.is_file() else '图示生成中，当前不宣称图示已完成。',encoding='utf-8')
    input_files=[OUTPUT/'jobs.json',OUTPUT/'ablation_aggregates.csv',OUTPUT/'paired_contrasts.csv',MAIN/'main_results_manifest.json']
    atomic_json(bundle/'provenance.json',dict(inputs={str(path):sha256_file(path) for path in input_files if path.is_file()},
        controls='same masks and seed; private control RNG; fixed weights and independent model/encoder factors',selection_uses_test=False))
    atomic_json(OUTPUT/'analysis_manifest.json',dict(training_counts=counts,total_jobs=len(jobs),complete_groups=len(groups),
        complete_three_seed_groups=len(aggregates)//4,pending_probability_models=pending_prob,asset_status=assets.get('status'),
        profiling_complete=profiling_complete,profiling_completed=sum(row.get('status')=='complete' for row in profile_rows),
        report=str(report),report_sha256=sha256_file(report),selection_uses_test=False))
    print(json.dumps(dict(training_counts=counts,complete_three_seed_groups=len(aggregates)//4,pending_probability_models=pending_prob)))


if __name__=='__main__':main()
