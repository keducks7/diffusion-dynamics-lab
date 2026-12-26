"""Render publication-sized trajectory plots from the EXP34-A CPU tables."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COCO, LLAVA = 'COCO500', 'LLaVA-Bench'
GROUPS = [('PERSISTENT_R3','Persistent lexical R3','#0072B2'),
          ('TRANSIENT_R3','Lexically disappeared','#D55E00')]
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'figure.facecolor':'white', 'savefig.bbox':'tight'})


def read(name):
    path = HERE / name
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def vals(rows, key):
    return [float(r[key]) if r[key] != 'MISSING' else float('nan') for r in rows]


def save(fig, name):
    fig.savefig(HERE / f'{name}.png', dpi=180)
    plt.close(fig)


def curves():
    data = read('confidence_curves.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11,7), layout='constrained')
    fig.suptitle('Confidence before the first write in the candidate span', fontsize=15)
    for i, panel in enumerate((COCO, LLAVA)):
        for mode, axis, title in (
                ('strict_pre_first_hits', axes[0,i], 'Observed matching frames'),
                ('fixed_pre_first_2_frames', axes[1,i], 'Same candidates on both pre-write rounds')):
            for status, label, color in GROUPS:
                rows = [r for r in data if r['panel']==panel and r['outcome']==status
                        and r['population']=='all' and r['alignment']==mode and int(r['offset'])<=8]
                if not rows:
                    axis.text(.48,.25,'No transient candidate with two pre-write frames',
                              transform=axis.transAxes,ha='center',color=color,fontsize=8)
                    continue
                x, y = vals(rows, 'offset'), vals(rows, 'p_mean_macro')
                all_x = range(int(min(x)),int(max(x))+1)
                by_x = dict(zip(x,y))
                axis.plot(all_x,[by_x.get(t,float('nan')) for t in all_x],
                          'o-',color=color,label=label,linewidth=2)
                for xr,yr,r in zip(x,y,rows):
                    axis.annotate(r['p_mean_images'],(xr,yr),xytext=(0,7 if status=='PERSISTENT_R3' else -12),
                                  textcoords='offset points',ha='center',color=color,fontsize=8)
            axis.set(title=f'{panel}  |  {title}', xlabel='Forwards since first online lexical hit',
                     ylabel='Image-macro mean Top-1 probability', ylim=(0,1), xticks=(range(9) if mode.startswith('strict') else [0,1]))
            axis.grid(axis='y', alpha=.22)
    axes[0,0].legend(loc='upper left',fontsize=9)
    fig.text(.5,-.015,'Point labels give contributing images. Every displayed frame is strictly before the span’s first actual write.',
             ha='center',fontsize=9)
    save(fig,'prewrite_confidence_curves')


def frontier():
    rows = read('trigger_empirical_frontier.csv.gz')
    bases = read('trigger_baselines.csv')
    fig, axs = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    fig.suptitle('Descriptive trade-off over all observed confidence cutoffs',fontsize=15)
    for i,panel in enumerate((COCO,LLAVA)):
        for j,mode in enumerate(('all_visible','current_writable')):
            ax=axs[i,j]
            for length,label,color in (('1','Current frame','#0072B2'),('2','Two consecutive frames, shared MASK','#D55E00')):
                use=[r for r in rows if r['panel']==panel and r['mode']==mode and r['consecutive']==length]
                xs=vals(use,'transient_triggered_images')
                ys=vals(use,'before_first_images')
                ax.plot(xs,ys,drawstyle='steps-post',color=color,label=label,linewidth=1.6)
                base=next(r for r in bases if r['panel']==panel and r['mode']==mode and r['consecutive']==length)
                ax.scatter(float(base['transient_triggered_images']),float(base['before_first_images']),
                           marker='o',color=color,edgecolor='white',s=55,zorder=3)
            ax.set(title=f'{panel}  |  {mode.replace("_"," ")}',
                   xlabel='Images with any transient lexical alarm',
                   ylabel='Images with a persistent R3 alarm before first write')
            ax.set(xlim=tuple(np.array(ax.get_xlim())*[0,1]),ylim=tuple(np.array(ax.get_ylim())*[0,1]))
            ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8,loc='lower right')
    fig.text(.5,-.018,'Dots use the corresponding lexical gate with no confidence cutoff. Curves are descriptive, with no cutoff selected.',ha='center',fontsize=9)
    save(fig,'trigger_tradeoff')


def q43():
    rows=read('Q43_F111_F116_positions.csv')
    frames=read('Q43_F111_F116_frames.csv')
    ts=list(range(111,117))
    event=next(r for r in read('retrospective_events.csv') if r['record_id']==frames[0]['record_id'])
    coords=json.loads(event['positions'])
    keys={(int(r['position']),int(r['forward'])):r for r in rows}
    mat=np.array([[float(keys[(j,t)]['p_top1']) if (j,t) in keys else np.nan for t in ts] for j in coords])
    fig,(ax,trend)=plt.subplots(2,1,figsize=(9,10),gridspec_kw={'height_ratios':[4,1.25]},layout='constrained')
    fig.suptitle('LLaVA-Bench Q43  |  later rabbit sentence',fontsize=15)
    cmap=plt.cm.YlGnBu.copy()
    cmap.set_bad('#dddddd')
    heat=ax.imshow(mat,vmin=0,vmax=1,cmap=cmap,aspect='auto')
    fig.colorbar(heat,ax=ax,pad=.025,label='Top-1 probability before writing a MASK')
    for i,j in enumerate(coords):
        for k,t in enumerate(ts):
            r=keys.get((j,t))
            if r:
                commit=r['actual_id']!='MISSING'
                switch=r['same_top1']=='False'
                suffix=' W' if commit else ' *' if switch else ''
                ax.text(k,i,f'{mat[i,k]:.3f}{suffix}',ha='center',va='center',fontsize=8,
                        color='white' if mat[i,k]>.72 else 'black',fontweight='bold' if commit else 'normal')
    ax.set(xticks=range(6),xticklabels=[f'F{t}' for t in ts],yticks=range(len(coords)),yticklabels=coords,
           ylabel='Zero-based generation position',
           xlabel='W = actual write   ·   * = Top-1 changed on the same MASK   ·   grey = already committed')
    trend.plot(ts,vals(frames,'p_mean'),'o-',color='#0072B2',label='Mean Top-1 p (remaining MASK)')
    trend.set(xlabel='Denoising Forward',ylabel='Probability',ylim=(0,1.07), xticks=ts)
    other=trend.twinx()
    other.bar(ts,vals(frames,'actual_count'),width=.34,color='#D55E00',alpha=.45,label='Actual target writes')
    other.set(ylabel='Target writes',ylim=(0,15),yticks=[0,5,10,15])
    trend.legend(handles=[*trend.lines,other.containers[0]],loc='lower left',fontsize=8)
    save(fig,'Q43_F111_F116')


if __name__=='__main__':
    curves()
    frontier()
    q43()
