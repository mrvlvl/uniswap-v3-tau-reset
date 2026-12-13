"""Optional Matplotlib panels for the A4 whitepaper, separate from the planned figures."""
from datetime import date

from plot_whitepaper import BLUE, RED, LINEAR, OUT, RESULTS, STRATEGIES, rows
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def differences(ax, starts):
    data = {(r['test_start'],r['strategy']): r for r in rows(LINEAR/'window_metrics.csv')}
    pairs = [(data[s,'linear_down_timer'],data[s,'linear_price_buffer']) for s in starts]
    for i,(timer,price) in enumerate(pairs):
        gap = (float(timer['terminal'])-float(price['terminal']))/10000
        equal = timer['tau']==price['tau']
        color = BLUE if equal else '#555555'
        ax.bar(i,gap,width=.56,facecolor=color if equal else 'white',edgecolor=color,
               lw=.7,hatch=None if equal else '////',zorder=3)
        if abs(gap)<1e-8:
            ax.scatter(i,0,color=BLUE,s=13,zorder=4)
        ax.annotate(f'{gap:+.2f}' if abs(gap)>1e-8 else '0', (i,gap),xytext=(0,4 if gap>=0 else -4),
                    textcoords='offset points', ha='center',va='bottom' if gap>=0 else 'top',fontsize=7)
    ax.set(title='(a) Timer minus price buffer with linear ranges',ylabel='Return gap (pp)',ylim=(-4.3,5.25))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE,label=r'Same $\tau$'),
                       Patch(facecolor='white',edgecolor='#555555',hatch='////',label=r'Different $\tau$')],
              loc='upper left',ncol=2)


def matched(ax, starts):
    data = {(r['test_start'],r['strategy']):r for r in
            rows(RESULTS/'garch_buffer_ablation_2026/comparison.csv')}
    for name,color,dx,title in [('price_buffer',BLUE,-.13,'Price buffer'),('down_timer',RED,.13,'Timer')]:
        y = []
        for s in starts:
            r=data[s,name]
            gap=float(r['delta_delay_usdc'])
            assert abs(float(r['buffered_terminal_usdc'])-float(r['matched_immediate_terminal_usdc'])-gap)<.005
            y.append(gap/10000)
        x=np.arange(len(y))+dx
        ax.vlines(x,0,y,colors=color,lw=1.5)
        ax.scatter(x,y,c=color,s=19,marker='o' if dx<0 else 's',label=title,zorder=3)
    ax.set(title=r'(b) GARCH buffers versus immediate resets at the same $k$',
           ylabel='Return gap (pp)',ylim=(-11,5.8),yticks=[-10,-7.5,-5,-2.5,0,2.5,5])
    ax.legend(loc='upper left',ncol=2)


def risk(ax,starts):
    names=['Linear / immediate','Linear / price','Linear / timer','GARCH / immediate',
           'GARCH / price','GARCH / timer','Hold WETH','Uniswap V2','Passive V3']
    metrics=rows(OUT.parent/'figures/window_metrics.csv')
    for i,name in enumerate(STRATEGIES):
        d={r['test_start']:float(r['mdd_daily_pct']) for r in metrics if r['strategy']==name}
        assert set(d)==set(starts)
        vals=np.array([d[s] for s in starts])
        median,worst=np.median(vals),max(vals)
        ax.hlines(i,median,worst,color='#98a6ba',lw=1.4)
        ax.scatter(vals,np.full(len(vals),i),s=11,color='#98a6ba',zorder=3)
        for value,color,sign,marker in [(median,BLUE,-1,'o'),(worst,RED,1,'D')]:
            ax.scatter(value,i,color=color,s=21,marker=marker,zorder=4)
            ax.annotate(f'{value:.2f}',(value,i),xytext=(5*sign,4 if sign<0 else 0),textcoords='offset points',
                        ha='right' if sign<0 else 'left',va='bottom' if sign<0 else 'center',fontsize=6.8,color=color,
                        bbox=dict(facecolor='white',alpha=.92,edgecolor='none',pad=.3))
    ax.set_yticks(range(9),names)
    ax.set(xlim=(0,42),ylim=(8.55,-.82),xlabel='Maximum drawdown from daily portfolio values (%)')
    ax.set_title('(c) Drawdown over ten 30-day windows',loc='left',pad=8)
    ax.legend(handles=[Line2D([],[],color=c,marker=m,ls='none',ms=4,label=t) for c,m,t in
                       [('#98a6ba','o','Window'),(BLUE,'o','Median'),(RED,'D','Worst')]],
              ncol=3,loc='lower right',bbox_to_anchor=(1,1.005),frameon=False,borderaxespad=0,columnspacing=.8)
    ax.grid(False,axis='y')
    for y in (2.5,5.5):
        ax.axhline(y,color='#999999',lw=.5)


def main():
    starts=[r['test_start'] for r in rows(LINEAR/'capital_by_window.csv')]
    labels=[date.fromisoformat(s).strftime('%d %b') for s in starts]
    fig,(a,b,c)=plt.subplots(3,1,figsize=(7.1,8.35),height_ratios=[1,1.16,2.1],layout='constrained')
    differences(a,starts)
    matched(b,starts)
    for ax in [a,b]:
        ax.axhline(0,color='black',lw=.65)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_xlim(-.5,len(labels)-.5)
    b.set_xlabel('Test window start (2026, UTC)')
    risk(c,starts)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/'candidate-panels.png',dpi=215)
    plt.close(fig)


if __name__=='__main__':
    main()
