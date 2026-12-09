"""Saved-output plots only; deliberately no latency or throughput metrics."""
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(__file__).resolve().parents[2]
    folder=root/'reports/a800_mini20_gpu4'
    s=json.loads((folder/'statistics.json').read_text())
    if s['status']!='complete':
        print('Figures deferred until all fixed diagnostics and validation calls complete');return
    figures=folder/'figures';figures.mkdir(exist_ok=True)
    groups=['simple_positive_control','historical_first4_per_task'];conditions=['official_auto','native_eager']
    colors=['#228833','#4477AA'];x=[0,1];width=.34
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    metrics=[('word_SRR',100,'Word adjacent SRR (%)'),('word_ARR',100,'Word adjacent ARR (%)'),('word_MRL_max',1,'Maximum word repetition run'),('length_mean',1,'Effective output tokens')]
    for ax,(key,scale,title) in zip(axes.flat,metrics):
        values=[]
        for i,c in enumerate(conditions):
            d=[s['conditions'][c]['groups'][g] for g in groups]
            yy=[r.get(key,0)*scale for r in d];values+=yy
            bars=ax.bar([v+(i-.5)*width for v in x],yy,width,label=c,color=colors[i])
            labels=[f"{v:.1f}\nn={r['analyzable_n']}" if key=='word_SRR' else (f'{v:.2f}' if key=='word_ARR' else f'{v:.1f}') for v,r in zip(yy,d)]
            ax.bar_label(bars,labels=labels,padding=3,fontsize=8)
        ymax=120 if key=='word_SRR' else max(max(values)*1.3,1)
        if key=='length_mean':ymax=max(ymax,560)
        ax.set(ylim=(0,ymax),xticks=x,xticklabels=['Simple controls (8)','Historical first prompts (8)'],ylabel=title)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Mini2.0 on A800-80G: native backend diagnostics\nL512 / B32 / steps32 per block / threshold .7; no latency test',fontsize=12)
    for ext in ['png','pdf']:fig.savefig(figures/f'mini20_native_backends.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
