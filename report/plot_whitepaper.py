"""English Matplotlib figures for the A4 whitepaper. Filename prefixes correspond to pages."""
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from build_figures import REPORT, INPUTS, LINEAR, GARCH, STRATEGIES, rows, date, load

OUT = REPORT / "preview"
BLUE, RED, GREEN = '#104e9d', '#cf2626', '#248240'
BAND, EMPTY = '#c4eebc', '#dedede'
UTC = timezone.utc
META = {"CreationDate": None, "ModDate": None}
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8.6, 'axes.grid': True, 'axes.axisbelow': 'line',
    'grid.color': '#b1b8c0', 'grid.linestyle': ':', 'grid.linewidth': .52,
    'axes.spines.top': True, 'axes.spines.right': True, 'axes.edgecolor': 'black',
    'axes.labelcolor': 'black', 'text.color': 'black', 'axes.linewidth': .58,
    'xtick.color': 'black', 'ytick.color': 'black', 'xtick.major.size': 2.6,
    'ytick.major.size': 2.6, 'legend.frameon': True, 'legend.edgecolor': '#a5a5a5',
    'legend.fancybox': False, 'legend.framealpha': .96, 'legend.fontsize': 7.1,
    'legend.handlelength': 1.6, 'legend.borderpad': .32, 'pdf.fonttype': 42,
    'path.simplify': False, 'timezone': 'UTC',
})


def save(fig, name, book=None):
    fig.savefig(OUT / (name + '.pdf'), metadata=META)
    if book:
        book.savefig(fig)
    plt.close(fig)


def band(ax, times, lo, hi, threshold=None):
    ax.fill_between(times, lo, hi, color=BAND, step='post', lw=0)
    for y in (lo, hi):
        ax.step(times, y, where='post', color=GREEN, lw=.6)
    if threshold is not None:
        ax.fill_between(times, threshold, lo, step='post', color=EMPTY, lw=0)
        ax.step(times, threshold, where='post', color='#505050', lw=.65, ls=':')


def reset(ax, t, price):
    ax.axvline(t, color=RED, ls=(0,(4,3)), lw=.87, zorder=3)
    ax.scatter(t, price, c=RED, edgecolor='white', linewidth=.48, s=22, zorder=5)


def legend_handles():
    return [Line2D([], [], color=BLUE, lw=1, label='ETH price'),
            Patch(facecolor=BAND, edgecolor=GREEN, lw=.5, label='LP range'),
            Patch(facecolor=EMPTY, label='Price buffer'),
            Line2D([], [], color=RED, lw=.9, ls='--', marker='o', ms=4, label='Executed reset')]


def model():
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.1),layout='constrained')
    p = np.linspace(1900,2100,501)
    z = np.sqrt(np.clip(p,1950,2050))
    x, y = 1/z - 1/np.sqrt(2050), z - np.sqrt(1950)
    w = 100*p*x/(p*x+y)
    a.axvspan(1950,2050,color=BAND,alpha=.72)
    a.plot(p,w,color=BLUE,label='WETH',lw=1.15)
    a.plot(p,100-w,color=RED,ls='--',label='USDC',lw=1.15)
    a.set(xlabel='ETH price (USDC)',ylabel='Share of position value (%)',yticks=range(0,101,25),
          xlim=(1900,2100),title='(a) Uniswap V3 position')
    a.legend(loc='center right')
    data=[r for r in rows(INPUTS / 'november_episodes.csv') if r['strategy']=='immediate']
    event=next(r for r in data if r['event']=='execute')
    ts=[date(r['timestamp']) for r in data]
    band(b,ts,[float(r['lower']) for r in data],[float(r['upper']) for r in data])
    b.plot(ts,[float(r['price']) for r in data],color=BLUE,lw=.95)
    reset(b,date(event['timestamp']),float(event['price']))
    b.set(xlabel='10 Nov 2026 (UTC)',ylabel='ETH price (USDC)',xlim=(ts[0],ts[-1]),
          title=r'(b) Immediate reset, $\tau=5$')
    b.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    b.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0,60,10)))
    b.legend(handles=legend_handles()[1::2],loc='upper right')
    return fig


def bars(ax, series, labels):
    ix=np.arange(len(labels))
    w=.76/len(series)
    for i,(name,values,color,hatch) in enumerate(series):
        x=ix+(i-(len(series)-1)/2)*w
        ax.bar(x,values,width=.9*w,label=name,facecolor=color,hatch=hatch,edgecolor='white',lw=.26)
        mask=np.isclose(values,0)
        ax.scatter(x[mask],np.zeros(mask.sum()),c=color,s=8,zorder=4)
    ax.set_xticks(ix, labels)
    ax.axhline(0,color='black',lw=.62)
    ax.set(xlim=(-.55,9.55),ylabel='Return gap (pp)',xlabel='Test window start (2026, UTC)')
    ax.margins(y=.16)
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.015),borderaxespad=0,ncol=len(series),columnspacing=1.1,frameon=False)


def comparison(prefix, start, stop, *, summary=None, show_times=True):
    moves=rows(INPUTS / (prefix+'_resets.csv'))
    samples=rows(INPUTS / (prefix+'_prices.csv'))
    points=[(date(r['timestamp']),float(r['price'])) for r in samples]
    points.extend((date(r['timestamp']),float(r['price'])) for r in moves)
    points.sort(key=lambda pair: pair[0])
    x,y=zip(*points)
    left,right=[datetime.fromisoformat(d).replace(tzinfo=UTC) for d in (start,stop)]
    fig=plt.figure(figsize=(7.1,4.35 if summary else 3.55))
    grid=fig.add_gridspec(2,1,left=.097,right=.958,top=.871 if summary else .86,
                          bottom=.45 if summary else .13,hspace=.33)
    a=fig.add_subplot(grid[0])
    b=fig.add_subplot(grid[1],sharex=a,sharey=a)
    a.tick_params(labelbottom=False)
    extents=[]
    for ax,kind,title in [(a,'price_buffer','Price buffer'),(b,'down_timer','Timer')]:
        sequence=[r for r in moves if r['strategy']==kind]
        active=[r for r in sequence if date(r['timestamp'])<=left][-1]
        resets=[r for r in sequence if r['event']=='execute' and left<date(r['timestamp'])<right]
        timeline=[active,*resets]
        times=[left,*[date(r['timestamp']) for r in resets],right]
        def step_values(key):
            return [float(r[key]) for r in timeline+timeline[-1:]]
        lo,hi=step_values('lower'),step_values('upper')
        threshold=step_values('threshold') if ax==a else None
        band(ax,times,lo,hi,threshold)
        extents.extend(lo+hi+(threshold or []))
        ax.plot(x,y,color=BLUE,lw=.78,zorder=2)
        for row in resets:
            t=date(row['timestamp'])
            reset(ax,t,float(row['price']))
            if show_times:
                ax.annotate(t.strftime('%d %b %H:%M'),(t,.945),xycoords=('data','axes fraction'),
                            xytext=(3,0),textcoords='offset points',ha='left',va='top',color='black',
                            fontsize=7.1,bbox=dict(facecolor='white',alpha=.91,edgecolor='none',pad=.65))
        tau,v=active['tau'],active['parameter']
        config=rf'$\eta={v}$ ({10*int(v)} USDC)' if ax==a else rf'$T={v}$ min'
        ax.set_title(rf"{'(a)' if ax==a else '(b)'} {title}, $\tau={tau}$, {config}",loc='left',pad=3)
        count = f'{len(resets)} resets' if resets else 'No resets'
        ax.set_title(count + ('  (2026, UTC)' if ax==a else ''),loc='right',pad=3,fontsize=7.5)
        ax.set_xlim(left,right)
    extents.extend(p for t,p in points if left<=t<=right)
    a.set_ylim(min(extents)-12,max(extents)+16)
    a.yaxis.set_major_locator(plt.MaxNLocator(4,steps=[1,1.5,2,5,10]))
    fig.text(.017,.66 if summary else .49,'ETH price (USDC)',ha='center',va='center',rotation=90)
    b.xaxis.set_major_locator(mdates.DayLocator(interval=1 if (right-left).days < 8 else 4))
    b.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.legend(handles=legend_handles(),loc='upper center',ncol=4,bbox_to_anchor=(.53,.998))
    if summary:
        labels,returns=summary
        bar=fig.add_axes([.097,.115,.861,.207])
        bar.set_title('(c) Net return relative to immediate resets',loc='left',pad=4)
        bars(bar,[('Price buffer',returns[:,1]-returns[:,0],BLUE,''),('Timer',returns[:,2]-returns[:,0],RED,'//')],labels)
    else:
        b.set_xlabel('Date (2026, UTC)',labelpad=2)
    return fig


def widths(labels, returns):
    fig,(a,b)=plt.subplots(2,1,figsize=(7.1,3.0),layout='constrained')
    start='2026-11-10'
    w=next(w for w in load(LINEAR/'results.json')['windows'] if w['test_start']==start)
    s=w['metrics']['linear_immediate']['settings']
    moves=[r for r in rows(GARCH/'moves.csv') if r['test_start']==start and r['strategy']=='immediate'
           and r['status']=='executed']
    t=[datetime.fromisoformat(r['execution_time']) for r in moves]+[datetime.fromisoformat(w['end_exclusive']).replace(tzinfo=UTC)]
    width=[float(r['new_upper'])-float(r['new_lower']) for r in moves]
    a.step(t,width+width[-1:],where='post',color=BLUE,lw=1.1,label='GARCH, actual')
    a.scatter(t[:-1],width,s=11,c=BLUE,zorder=3)
    a.axhline(s['width']*(2*s['tau']+1),color=RED,ls='--',lw=1,label='Fixed, before tick rounding')
    a.set(ylabel='Width (USDC)',xlim=(t[0],t[-1]))
    a.set_title('(a) Range width with immediate resets, 2026 (UTC)',loc='left')
    a.margins(y=.16)
    a.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    a.legend(loc='lower right',ncol=2)
    b.set_title('(b) Return difference: GARCH minus fixed width (pp)',loc='left')
    bars(b,[(n,returns[:,i+3]-returns[:,i],c,h) for i,(n,c,h) in enumerate(
         [('Immediate',GREEN,''),('Price buffer',BLUE,'//'),('Timer',RED,'xx')])],labels)
    return fig


def results(labels, returns):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.52),layout='constrained',gridspec_kw={'width_ratios':(2.15,1)})
    m=max(30,abs(returns).max())
    im=a.imshow(returns.T,cmap='RdBu',vmin=-m,vmax=m,aspect='auto',interpolation='nearest')
    a.grid(False)
    a.set_xticks(range(len(labels)),labels,rotation=47,ha='right')
    a.set_yticks(range(9),['Fixed / immediate','Fixed / price','Fixed / timer','GARCH / immediate',
                           'GARCH / price','GARCH / timer','Hold WETH','Uniswap V2','Passive V3'])
    a.set_title('(a) Net returns (%), window winners circled',loc='left')
    a.set_xlabel('Test window start (2026, UTC)')
    for y in [2.5,5.5]:
        a.axhline(y,color='white',lw=1)
    for c,size,lw in [('white',41,1.3),('black',29,.7)]:
        a.scatter(range(len(labels)),returns.argmax(axis=1),s=size,facecolor='none',edgecolor=c,lw=lw)
    fig.colorbar(im,ax=a,fraction=.04,pad=.02,ticks=[-30,-15,0,15,30])
    r=next(r for r in rows(GARCH/'attribution.csv') if r['test_start']=='2026-11-10'
           and r['strategy']=='down_timer' and r['reference']=='immediate')
    v=np.array([float(r['delta_inventory_usdc']),float(r['delta_lp_fees_usdc']),
                -float(r['extra_cost_usdc']),float(r['delta_usdc'])])/1000
    assert np.isclose(sum(v[:3]),v[-1])
    b.barh(range(4),v,color=[RED]*3+[BLUE],height=.48)
    b.grid(False,axis='y')
    for i,val in enumerate(v):
        b.annotate(f'{val:.2f}',(val,i),xytext=(-3,0),textcoords='offset points',ha='right',va='center',fontsize=7)
    b.set_yticks(range(4),['Inventory','LP fees','Costs','Total'])
    b.set(xlim=(-152,4),xticks=[-150,-100,-50,0],xlabel='Gap (thousand USDC)')
    b.set_title('(b) GARCH, 10 Nov 2026\nTimer minus immediate',loc='left')
    b.invert_yaxis()
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    windows=rows(LINEAR/'capital_by_window.csv')
    labels=[datetime.fromisoformat(r['test_start']).strftime('%d %b') for r in windows]
    returns=np.array([[float(r[k])/10000-100 for k in STRATEGIES] for r in windows])
    focus=('september_2026','2026-09-11T15:00','2026-09-16T12:00')
    with PdfPages(OUT/'whitepaper-figures.pdf',metadata=META) as book:
        save(model(),'01_position',book)
        save(comparison(*focus,summary=(labels,returns)),'03_buffers',book)
        save(widths(labels,returns),'04_garch',book)
        save(results(labels,returns),'05_results',book)
    focus_plot = comparison(*focus)
    focus_plot.savefig(OUT / 'buffer-resets.png', dpi=245)
    save(focus_plot,'buffer-resets')
    save(comparison('september_2026','2026-09-11T00:00:11','2026-10-11',show_times=False),'full-window')
    save(comparison('august','2026-08-31','2026-09-06'),'august-window')


if __name__=='__main__':
    main()
