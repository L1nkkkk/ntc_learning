"""Post-run analysis only. Generate diagnostic tables and charts from a verified archive."""
from pathlib import Path
import csv

from pilot001 import ARCHS, DEST, HERE, read
from quality001 import measured
from verify001 import verify


def table(file, rows):
    with file.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def phase_rows(raw):
    logs = [('pilot',raw['phases'])]
    logs += [(k+'_float',v['phases']) for k,v in raw['trajectories'].items()]
    logs += [(k+'_bank',v) for k,v in raw['encoding'].items()]
    logs += [(k,v['phases']) for k,v in raw['models'].items()]
    for tag,entries in logs:
        for x in entries:
            row = dict(tag=tag,phase=x['phase'],seconds=x['seconds'],
                       peak_allocated_B=x.get('peak_allocated'),peak_reserved_B=x.get('peak_reserved'))
            for end in ('start','end'):
                for field in ('free','total','allocated','reserved'):
                    row[end+'_'+field+'_B'] = x[end].get(field)
                for field in ('rss','process_peak','total','free'):
                    row[end+'_host_'+field+'_B'] = x[end]['host'].get(field)
            yield row


def render(folder, out, smoke=False):
    verify(folder,smoke)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    raw = read(folder/'raw.json')
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    table(out/'phases.csv',list(phase_rows(raw)))
    stages,curve = [],[]
    for tag,m in sorted(raw['models'].items()):
        for label in ('float','fp16','u8','fast','qat','selected','refit','vulkan'):
            if label=='vulkan':
                v = measured(m['validation'])
                mse = [q['mse_channel'] for q in m['validation']['quality']]
            else:
                v = m['stages'][label]
                mse = v['mse']
            stages.append(dict(tag=tag,stage=label,q35_db=v['q35'],lod0_db=v['lod0'],
                               intra_db=v['intra'],cross_db=v['cross'],
                               mse35=sum(x for i,x in enumerate(mse) if i%8)/35))
    table(out/'stages.csv',stages)
    for arch in ARCHS:
        fig,axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True)
        for order,color,label,mk in [('R','#16548d','R  random','o'),('S','#bc501a','S  shuffled','D')]:
            name = arch+order
            knots = raw['trajectories'][name]['knots']
            for i,e in enumerate(knots):
                x,y = e['seconds'],e['quality']['q35']
                axes[0].scatter(x,y,c=color,marker=mk,s=43,label=label if not i else None)
                row = dict(path=name,step=e['step'],float_s=x,float_db=y,
                           measured_phase_sum_s=None,vulkan_db=None)
                if i>=2:
                    tag = name+str(i-1)
                    model = raw['models'][tag]
                    phases = raw['encoding'][tag]+model['phases']
                    seconds = x+sum(p['seconds'] for p in phases if not p['phase'].startswith('refresh_'))
                    db = measured(model['validation'])['q35']
                    row.update(measured_phase_sum_s=seconds,vulkan_db=db)
                    axes[1].scatter(seconds,db,c=color,marker=mk,s=43)
                    axes[1].annotate(tag[2:],(seconds,db),xytext=(0,10 if order=='R' else -15),
                                     textcoords='offset points',ha='center',color=color)
                curve.append(row)
        axes[0].set_ylabel('Validation Q35 (dB)')
        for ax,title,xlabel in zip(axes,['Float grid and head','BC7 + FP16, Vulkan readback'],
                                   ['Instrumented training (s)','Training + measured codec stages (s)']):
            ax.set_title(title,fontsize=11,pad=12)
            ax.set_xlabel(xlabel)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(color='#d9e2e8',alpha=.7)
            ax.set_axisbelow(True)
            ax.margins(x=.18,y=.2)
        fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.77,wspace=.11)
        fig.legend(loc='upper right',frameon=False,ncol=2,bbox_to_anchor=(.99,.985))
        name = 'Synthetic smoke' if smoke else 'Simple floor, 1024 px'
        fig.text(.045,.918,f'{arch}   /   {name}',weight='bold',size=14)
        fig.text(.045,.038,'Diagnostic samples only. Excludes unmeasured overhead, extra controls and holdout.',size=9)
        fig.savefig(out/(arch+'.png'),dpi=160)
        plt.close(fig)
    table(out/'curves.csv',curve)


if __name__=='__main__':
    render(DEST,HERE/'analysis/pilot')
