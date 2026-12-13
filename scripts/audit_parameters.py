"""Recompute parameter counts directly from instantiated models."""
import csv
from pathlib import Path
from dose_se.config import Config
from dose_se.parameter_audit import audit

ROOT = Path(__file__).resolve().parents[1]
variants = ['baseline', 'innovation', 'statistics_only']
counts = {name: audit(Config.load(ROOT / 'configs' / f'{name}.json')) for name in variants}
b, v = counts['baseline'], counts['innovation']
assert b['nonconditioning_total'] == v['nonconditioning_total']
assert b['registered_total'] - v['registered_total'] == b['conditioning_total'] - v['conditioning_total']
assert v == counts['statistics_only']
with (ROOT / 'results/parameter_audit.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['component', *variants]); w.writerows([k, *(counts[n][k] for n in variants)] for k in b)
for key in ('conditioning_total', 'registered_total', 'forward_used_total'):
    print(f'{key}: {b[key]:,} -> {v[key]:,}; ratio {b[key]/v[key]:.5f}x; reduction {100*(1-v[key]/b[key]):.5f}%')
