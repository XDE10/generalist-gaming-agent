"""[CPU 功能验证] Plot the recorded 59-grid timeline without interpolating actions."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle

def main(root):
    colors={'MISSING':'#cbd5e1','SKIP':'#4c78a8','NON_SKIP':'#16a085'}
    fig,axes=plt.subplots(2,1,figsize=(17,4.6),sharex=True)
    for ax,arm in zip(axes,('control130','rtc')):
        rows=json.loads((root/(arm+'-59grid.json')).read_text(encoding='utf-8'))
        summary=json.loads((root/(arm+'.json')).read_bytes())
        for r in rows:
            k='MISSING' if not r['decision_recorded'] else 'SKIP' if r['tool']=='skip' else 'NON_SKIP'
            ax.add_patch(Rectangle((r['grid']-.47,0),.94,1,color=colors[k],linewidth=0))
            if r['program_left_s'] and r['program_left_s']>0:
                ax.plot(r['grid'],1.12,'v',color='#8e44ad',markersize=4)
        ax.set_ylim(-.05,1.3);ax.set_yticks([]);ax.set_xlim(.4,59.6)
        ax.set_title(f'{arm}: missed {summary["missed_grids"]}/59; accepted non-skip {summary["accepted_non_skip"]}/59',loc='left',fontsize=12)
        for s in ax.spines.values():s.set_visible(False)
        ax.tick_params(axis='x',length=0)
    axes[-1].set_xticks([1,5,10,15,20,25,30,35,40,45,50,55,59])
    axes[-1].set_xlabel('Eligible decision grid (observation frame = grid x 4; 20 FPS)',fontsize=10)
    fig.suptitle('CPU fixture: 350 ms injected Actor latency, identical seed, 59 eligible grids',fontsize=14,x=.05,ha='left')
    handles=[Patch(facecolor=c,label=l) for l,c in colors.items()]
    handles.append(plt.Line2D([0],[0],marker='v',color='w',markerfacecolor='#8e44ad',label='Program active at observed grid',markersize=6))
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.045,.02),ncol=4,frameon=False)
    fig.text(.05,.005,'Missing observations stay unknown. SKIP may preserve a running program. No GPU, causal-effect, or game-score claim.',fontsize=9,color='#374151')
    fig.tight_layout(rect=(.035,.12,.995,.91))
    fig.savefig(root/'timeline59.svg',bbox_inches='tight')
    fig.savefig(root/'timeline59.png',dpi=150,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path);main(p.parse_args().trial)
