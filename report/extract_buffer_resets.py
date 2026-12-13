"""Reproduce the two calibrated single-range paths for Figure 2, offline."""
import csv
from datetime import datetime
from pathlib import Path

from tau_reset.chain import UTC, read_json
from tau_reset.replay import assert_digest
from tau_reset.simulate import Headers, SingleRangePortfolio, TRACE_HEADER, run
from tau_reset.strategy import Rule, Settings, boundary

ROOT = Path(__file__).resolve().parents[1]
LINEAR = ROOT / 'experiments/results/single_range_linear_2026'
ARCHIVE = ROOT / 'data/processed/ethereum'



class Trace:
    def __init__(self, settings, rule):
        self.settings = settings
        self.rule = rule
        self.executions = []
        self.prices = {}
        self.signal = None

    def writerow(self, row):
        r = dict(zip(TRACE_HEADER, row, strict=True))
        t, p = r['timestamp'], r['price']
        if r['event'] == 'swap':
            # Keep intrahour extrema in their original order, plus the hourly close.
            if self.rule.kind == 'price_buffer':
                self.prices.setdefault(t // 3600, []).append((t, p))
            if r['due_block'] is not None and self.signal is None:
                self.signal = (r['block'], t, r['side'])
        if r['event'] not in ('initial', 'execute'):
            return
        c, tau, width = r['center'], self.settings.tau, self.settings.width
        if r['event'] == 'execute':
            assert self.signal and self.signal[0] + self.settings.lag == r['block']
        block, signal_time, side = self.signal or ('', '', 0)
        self.executions.append(dict(strategy=self.rule.kind, event=r['event'], tau=tau,
            parameter=self.rule.parameter, signal_block=block, signal_time=signal_time, side=side,
            block=r['block'], timestamp=t, price=p, lower=boundary(c-tau,width)[2],
            upper=boundary(c+tau+1,width)[2], threshold=boundary(c-tau-self.rule.parameter,width)[2]
            if self.rule.kind == 'price_buffer' else ''))
        self.signal = None


def write(name, rows):
    with (ROOT / 'report/inputs' / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def extract(start, prefix):
    saved = read_json(LINEAR / 'results.json')
    window = next(w for w in saved['windows'] if w['test_start'] == start)
    verified = read_json(ARCHIVE / 'verified.json')
    assert saved['events_sha256'] == verified['events_sha256']
    assert_digest(ARCHIVE / 'events.jsonl.gz', saved['events_sha256'])
    headers = Headers(ARCHIVE / 'execution_headers.json', None)
    ref = read_json(LINEAR.parent / 'exit_widths_2026/results.json')
    assert ref['events_sha256'] == verified['events_sha256']
    for day in (start, window['end_exclusive']):
        verified['limits'].setdefault(day, {'previous': ref['boundaries'][day]})
    for path in LINEAR.parent.glob('*/execution_headers.json'):
        archive = read_json(path)
        if archive.get('events_sha256') == verified['events_sha256']:
            headers.rows.update(archive['headers'])
    variants, traces = [], {}
    for name in ('linear_price_buffer', 'linear_down_timer'):
        ref = window['metrics'][name]
        rule, settings = Rule(**ref['rule']), Settings(**ref['settings'])
        traces[name] = Trace(settings, rule)
        variants.append((name, rule, settings))
    metrics, _ = run(ARCHIVE, verified, variants, start, window['end_exclusive'], headers,
                     traces=traces, detailed=False, portfolio_factory=SingleRangePortfolio)
    events = []
    for name, trace in traces.items():
        ref = window['metrics'][name]
        assert abs(metrics[name]['terminal'] - ref['terminal']) < .005
        assert len(trace.executions) == 1 + ref['resets']
        print(name, metrics[name]['terminal'])
        for event in trace.executions:
            print(datetime.fromtimestamp(event['timestamp'], UTC), event['side'], round(event['price'], 2))
        events.extend(trace.executions)
    samples = []
    for points in traces['linear_price_buffer'].prices.values():
        idx = range(len(points))
        for i in sorted({min(idx, key=lambda i: points[i][1]), max(idx, key=lambda i: points[i][1]), len(points)-1}):
            samples.append(dict(timestamp=points[i][0], price=points[i][1]))
    write(prefix + '_resets.csv', events)
    write(prefix + '_prices.csv', samples)


if __name__ == '__main__':
    extract('2026-09-11', 'september_2026')
    extract('2026-08-12', 'august')
