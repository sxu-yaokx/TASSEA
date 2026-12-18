"""Plot only observed, complete seed groups from the current ablation snapshot."""

import csv
import json
from pathlib import Path
from statistics import mean,stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research.unified_aux_20261017.project_config import CHAT_MODELS, DATASETS, OUTPUT


def main() -> None:
    folder=OUTPUT/'figures';folder.mkdir(exist_ok=True)
    colors=('#0072B2','#E69F00','#009E73','#CC79A7');markers=('o','s','^','D')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    table=OUTPUT/'ablation_aggregates.csv'
    if table.is_file():
        with table.open(encoding='utf-8-sig') as handle:rows=list(csv.DictReader(handle))
        lookup={(r['dataset'],r['variant'],r['prediction']):r for r in rows if r['method']=='HGNN' and r['split']=='test'}
        conditions=[(v,p) for p in ('base','plus_probability') for v in ('width','struct','align','full')]
        if all((d,v,p) in lookup for d in DATASETS for v,p in conditions):
            fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            for axis,metric,label in zip(axes,('acc','macro_f1'),('Accuracy (%)','Macro-F1 (%)')):
                for index,dataset in enumerate(DATASETS):
                    y=[float(lookup[dataset,v,p][metric+'_mean']) for v,p in conditions]
                    error=[float(lookup[dataset,v,p][metric+'_sd']) for v,p in conditions]
                    axis.errorbar(np.arange(8)+(index-1.5)*.14,y,yerr=error,fmt=markers[index],color=colors[index],
                        markersize=4,capsize=2,label=dataset,linestyle='none')
                axis.set(xticks=np.arange(8),xticklabels=['X+0','+S','+A','+S+A','X+0\n+P','+S\n+P','+A\n+P','+S+A\n+P'],ylabel=label)
                axis.axvline(3.5,color='.7',linewidth=.8);axis.grid(axis='y',alpha=.15)
            axes[0].legend(fontsize=8,ncol=2)
            fig.savefig(folder/'module_ablation.png',dpi=180);fig.savefig(folder/'module_ablation.svg');plt.close(fig)
        valid={(r['dataset'],r['variant']):r for r in rows if r['method']=='HGNN' and r['split']=='valid' and r['prediction']=='plus_probability'}
        grids=[('alpha',[(0.,'alpha_0.0'),(.0625,'alpha_0.0625'),(.125,'alpha_0.125'),(.25,'full'),(.5,'alpha_0.5'),(1.,'alpha_1.0')]),
            ('gamma',[(0.,'gamma_0.0'),(.5,'gamma_0.5'),(1.,'full'),(2.,'gamma_2.0')]),
            ('dimension',[(128,'dim_128'),(256,'dim_256'),(512,'full')]),
            ('K',[(4,'k_4'),(8,'k_8'),(16,f'llm_{CHAT_MODELS[1]}_local'),(32,'k_32')])]
        asset_path=OUTPUT/'asset_progress.json'
        assets=json.loads(asset_path.read_text(encoding='utf-8')) if asset_path.is_file() else {}
        infeasible={item['task'] for item in assets.get('infeasible',[])}
        infeasible|={item['task'] for item in assets.get('failed',[]) if 'fails the predeclared occupancy gate' in item['error']}
        def available_grid(dataset,parameter,grid):
            return [(point,variant) for point,variant in grid if parameter!='K' or f'{dataset}/k{point}' not in infeasible]
        if all((dataset,variant) in valid for dataset in DATASETS for parameter,grid in grids for _,variant in available_grid(dataset,parameter,grid)):
            for metric,label in (('acc','Accuracy'),('macro_f1','Macro-F1')):
                fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
                for axis,(parameter,grid) in zip(axes.flat,grids):
                    for index,dataset in enumerate(DATASETS):
                        observed=available_grid(dataset,parameter,grid)
                        axis.errorbar([point for point,_ in observed],
                            [float(valid[dataset,variant][metric+'_mean']) for _,variant in observed],
                            yerr=[float(valid[dataset,variant][metric+'_sd']) for _,variant in observed],
                            color=colors[index],marker=markers[index],markersize=4,capsize=2,label=dataset)
                    axis.set(xlabel=parameter,ylabel='Validation '+label+' (%)');axis.grid(alpha=.15)
                axes.flat[0].legend(fontsize=8)
                fig.savefig(folder/f'hyperparameters_{metric}.png',dpi=180)
                fig.savefig(folder/f'hyperparameters_{metric}.svg');plt.close(fig)
    beta=OUTPUT/'beta_validation.csv'
    if beta.is_file():
        with beta.open(encoding='utf-8-sig') as handle:rows=list(csv.DictReader(handle))
        fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        for axis,metric,label in zip(axes,('acc','macro_f1'),('Validation Accuracy (%)','Validation Macro-F1 (%)')):
            for index,dataset in enumerate(DATASETS):
                subset=[r for r in rows if r['dataset']==dataset]
                x=sorted({float(r['beta']) for r in subset})
                values=[[float(r[metric]) for r in subset if float(r['beta'])==point] for point in x]
                assert all(len(v)==3 for v in values)
                axis.errorbar(x,[mean(v) for v in values],yerr=[stdev(v) for v in values],
                    color=colors[index],marker=markers[index],markersize=4,capsize=2,label=dataset)
            axis.set(xlabel='Probability fusion weight beta',ylabel=label);axis.grid(alpha=.15)
        axes[0].legend(fontsize=8)
        fig.savefig(folder/'beta_validation.png',dpi=180);fig.savefig(folder/'beta_validation.svg');plt.close(fig)
    (folder/'captions.md').write_text(
        '# 图注\n\nmodule_ablation：HGNN四数据集的S/A/P组合；X+0为同宽零填充，左右两半分别P关/开。点与误差条为3个配对seed的均值±样本标准差，不作独立样本显著性标记。\n\n'
        'beta_validation：固定完整输入logits与缓存概率，仅改变输出融合β；展示验证集3seed均值±样本标准差；测试集不参与选β。\n\n'
        'hyperparameters_acc/macro_f1：验证集α、γ、d、K四组单因素曲线，点与误差条为三seed均值±样本SD。K系列固定Plus与本地编码器；Twitch K32因占用率检查未通过无数据点，曲线不填0，不更换算法。\n',encoding='utf-8')


if __name__=='__main__':main()
