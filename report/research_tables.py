"""Recompute the whitepaper's Markdown tables from saved experiments. No network required."""
import argparse
import csv
from collections import defaultdict
from datetime import date
from pathlib import Path
import statistics as stat

REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / 'experiments/results'
LINEAR = RESULTS / 'single_range_linear_2026'
GARCH = RESULTS / 'garch_buffer_joint_grid_2026'
PASSIVE = RESULTS / 'exit_widths_2026'
SEPT = RESULTS / 'fractal_onchain_september_2024'
EXAMPLE = '2026-09-11'
CAPITAL = 1_000_000
RULES = ['immediate', 'price_buffer', 'down_timer']
ACTIVE = [group + '_' + rule for group in ('linear','garch') for rule in RULES]
ALL = ACTIVE + ['hold_weth','v2','passive_v3']
NAMES = ['Fixed / immediate','Fixed / price buffer','Fixed / timer','GARCH / immediate',
         'GARCH / price buffer','GARCH / timer','B&H 100% WETH','Uniswap V2','Passive V3']


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def fmt(x, digits=2):
    return f'{float(x):,.{digits}f}'.replace('-', '−')


def table(head, body):
    lines = [head, [':---'] + ['---:'] * (len(head)-1), *body]
    assert all(len(line)==len(head) for line in lines)
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in lines)


def selections(starts, metrics):
    groups = defaultdict(list)
    for path, prefix, width, delay in [
        (LINEAR,'linear','tau','parameter'), (GARCH,'garch','k','buffer'),
        (PASSIVE,'garch','parameter',None)]:
        for r in read(path/'calibration.csv'):
            if delay is None and r['strategy']!='garch_exit':
                continue
            rule = r['strategy'] if delay else 'immediate'
            name = prefix+'_'+rule
            candidate = dict(start=r['test_start'],calibration_start=r['calibration_start'],strategy=name,
                             width=float(r[width]),delay=int(r[delay]) if delay else 0,
                             terminal=float(r['terminal']),resets=int(r['resets']),selected=r['selected']=='True')
            groups[r['test_start'], name].append(candidate)
    chosen = {}
    for start in starts:
        for i,name in enumerate(ACTIVE):
            group = groups[start,name]
            assert len(group)==[5,45,45,8,72,72][i]
            win = max(group,key=lambda r:(r['terminal'],-r['resets'],-r['width'],-r['delay']))
            assert win['selected'] and sum(r['selected'] for r in group)==1
            assert (date.fromisoformat(start)-date.fromisoformat(win['calibration_start'])).days==60
            test = metrics[start,name]
            assert float(test['tau' if i<3 else 'k'])==win['width']
            assert int(float(test['price_buffer_usdc'])) == (10*win['delay'] if i%3==1 else 0)
            assert int(float(test['timer_minutes'])) == (win['delay'] if i%3==2 else 0)
            tied = sum(r['terminal']==win['terminal'] for r in group)
            chosen[start,name]=dict(**win, tied_maxima=tied, test_capital=float(test['terminal']))
    return chosen


def params(r, pair=False):
    w = f"{r['width']:g}"
    if r['strategy'].endswith('immediate'):
        return w
    if pair:
        return f"({w}, {r['delay']})"
    return f"{w}/{r['delay']}"


def regimes(starts, metrics):
    daily=defaultdict(list)
    for path,prefix in [(LINEAR/'daily_linear.csv',''),(GARCH/'daily.csv','garch_'),(PASSIVE/'daily.csv','')]:
        for r in read(path):
            name=prefix+r['strategy']
            value=float(r['capital'])
            if name=='hold':
                name,value='hold_weth',2*value-CAPITAL
            if name in ALL:
                daily[r['test_start'],name].append((r['day'],r['regime'],value))
    groups=defaultdict(list)
    for start in starts:
        for name in ALL:
            v=sorted(daily[start,name])
            assert len(v)==30 and [x[:2] for x in v]==[x[:2] for x in sorted(daily[start,ALL[0]])]
            last=peak=CAPITAL
            dd=0
            returns=[]
            for day,regime,value in v:
                returns.append(value/last-1)
                groups[regime,name].append(returns[-1]*10000)
                last=value
                peak=max(peak,value)
                dd=max(dd,1-value/peak)
            assert abs(last-CAPITAL-float(metrics[start,name]['net_pnl_usdc']))<.005
            sharpe=365**0.5*stat.mean(returns)/stat.stdev(returns)
            assert abs(sharpe-float(metrics[start,name]['sharpe']))<1e-6
            assert abs((last/CAPITAL-1)*100-float(metrics[start,name]['return_pct']))<1e-6
            assert abs(dd*100-float(metrics[start,name]['mdd_daily_pct']))<1e-6
    return groups


def generate():
    data=read(REPORT/'figures/window_metrics.csv')
    metrics={(r['test_start'],r['strategy']):r for r in data}
    starts=sorted({d for d,n in metrics})
    assert len(starts)==10 and len(metrics)==len(data)==90
    dates=[date.fromisoformat(s).strftime('%d %b') for s in starts]
    test={(r['test_start'],r['strategy']):r for r in read(LINEAR/'window_metrics.csv')}
    selected=selections(starts,test)
    for key,r in selected.items():
        assert abs(r['test_capital']-CAPITAL-float(metrics[key]['net_pnl_usdc']))<.005
    def grid(names, symbol):
        return table(['Test start']+dates, [[label]+[params(selected[d,n]) for d in starts]
                     for n,label in zip(names,[symbol,symbol+' / $\\eta$',symbol+' / $T$'])])

    checks=read(SEPT/'table2_builtin.csv')
    tab1=[]
    for r in checks:
        pair=lambda k:' / '.join(fmt(float(r[f'{src}_{k}'])/1000,1) for src in ('publication','fractal'))
        tab1.append([r['tau_paper'],r['initial_width_usdc'],r['publication_epochs']+' / '+r['fractal_epochs'],
                     pair('lp_fees'),pair('gas'),fmt((float(r['fractal_lp_fees'])/float(r['publication_lp_fees'])-1)*100)])
    yield table(['$\\tau$','Width','Epochs','LP fees','Gas','Fee increase, %'],tab1)

    bridge=read(SEPT/'table2_fee_bridge.csv')
    inventory=read(RESULTS/'urusov_tables/table2_fee_attribution.csv')
    columns=[]
    for r in checks:
        steps=[float(v['change_usdc']) for v in bridge if v['tau']==r['tau_paper'] and v['change_usdc']]
        assert len(steps)==10 and abs(sum(steps)-float(r['fractal_minus_publication_lp_fees']))<.005
        parts=[float(v['change_usdc']) for v in inventory if v['tau']==r['tau_paper']
               and v['step'] in ('mark_every_swap','fixed_liquidity')]
        assert len(parts)==2 and abs(sum(parts)-steps[1])<.005
        steps[1:2]=parts
        columns.append([fmt(v) for v in [*steps,sum(steps)]])
    labels=['Use unrounded fees from the authors’ data','Mark inventory to market after each swap','Hold LP liquidity constant between resets',
            'Include the new position in total liquidity','Use observed swap fees',
            'Allocate fees at the final swap price','Use observed active liquidity',
            'Remove exclusions based on the fitted profile','Use all swaps, spot prices and input-token fees',
            'Use one position on the USDC grid and charge gas at entry','Apply Fractal’s range and reset rules','Total']
    yield table(['Change in assumptions','$\\tau=2$','$\\tau=5$','$\\tau=10$'],
                [[label,*v] for label,v in zip(labels,zip(*columns))])
    yield grid(ACTIVE[:3],'$\\tau$')
    assert [selected[EXAMPLE,n]['tied_maxima'] for n in ACTIVE[1:3]] == [8, 5]
    names=ACTIVE[:3]+ALL[6:]
    case=[metrics[EXAMPLE,n] for n in names]
    body=[['Parameters']+[params(selected[EXAMPLE,n], pair=True) for n in names[:3]]+['100% WETH','—','$\\tau=5$'],
          ['60-day calibration return, %']+[fmt((selected[EXAMPLE,n]['terminal']/CAPITAL-1)*100) for n in names[:3]]+['—']*3]
    for label,field,scale,digits in [
        ('Resets','resets',1,0),('Turnover (swap volume / $W_0$)','turnover',1,2),('LP fees','lp_fees_usdc',.001,2),
        ('Costs','cost_usdc',.001,2),('Net P&L','net_pnl_usdc',.001,2),
        ('Ending wealth','net_pnl_usdc',.001,2),('30-day test return, %','return_pct',1,2),
        ('MDD, %','mdd_daily_pct',1,2),('Sharpe ratio','sharpe',1,2)]:
        body.append([label]+[fmt((float(m[field])+(CAPITAL if label=='Ending wealth' else 0))*scale,digits)
                             if m[field] else 'In reserves' for m in case])
    yield table(['Metric','Baseline','Price buffer','Timer','B&H','V2','V3'],body)
    yield grid(ACTIVE[3:],'$k$')
    moves={r['strategy']:float(r['new_upper'])-float(r['new_lower']) for r in read(GARCH/'moves.csv')
           if r['reason']=='initial' and r['test_start']==EXAMPLE}
    body=[]
    for i,rule in enumerate(RULES):
        a,b=ACTIVE[i],ACTIVE[i+3]
        delta=[float(metrics[s,b]['return_pct'])-float(metrics[s,a]['return_pct']) for s in starts]
        win=selected[EXAMPLE,b]
        k = f"{win['width']:g}"
        eta = win['delay'] if i == 1 else '—'
        timer = win['delay'] if i == 2 else '—'
        body.append([['Immediate','Price buffer','Timer'][i],f'{k} / {eta} / {timer}',fmt(moves[rule]),fmt((win['terminal']/CAPITAL-1)*100),
                    metrics[EXAMPLE,b]['resets'],fmt(metrics[EXAMPLE,b]['return_pct']),fmt(delta[starts.index(EXAMPLE)]),fmt(stat.median(delta)),
                    str(sum(x>0 for x in delta))+'/10'])
    yield table(['Reset rule','Parameters $k$ / $\\eta$ / $T$','Initial width, USDC','60-day calibration return, %','Resets','30-day test return, %','$\\Delta R$, pp','Median $\\Delta R$ over 10 windows, pp','Wins over 10 windows'],body)
    body=[]
    for n,label in zip(ALL,NAMES):
        group=[metrics[s,n] for s in starts]
        def med(key):
            return stat.median(float(m[key]) for m in group)
        body.append([label,fmt(med('return_pct')),fmt(med('mdd_daily_pct')),fmt(med('sharpe')),
                     fmt(med('turnover')),fmt(med('lp_fees_usdc')/1000,1) if n!='v2' else '—',
                     fmt(med('cost_usdc'),0),sum(int(m['resets']) for m in group),sum(int(m['winner']) for m in group)])
    yield table(['Strategy','$R$, %','MDD, %','Sharpe ratio','Turnover','LP fees, 1,000 USDC','Costs, USDC','Resets','Wins'],body)
    groups=regimes(starts,metrics)
    body=[]
    for regime,label in [('up','Uptrend'),('mixed','Mixed'),('down','Downtrend')]:
        body.append([label,len(groups[regime,ALL[0]])]+[fmt(stat.mean(groups[regime,n]),1) for n in ALL])
    yield table(['Regime','Days','F0','FP','FT','G0','GP','GT','B&H','V2','V3'],body)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Check the tables in whitepaper.md')
    args=parser.parse_args()
    tables=list(generate())
    if args.check:
        source=(REPORT/'whitepaper.md').read_text()
        assert all(t in source for t in tables)
        print(f'{len(tables)} tables verified')
    else:
        print('\n\n'.join(tables))
