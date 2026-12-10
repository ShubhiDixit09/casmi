import json
from pathlib import Path
d=Path('casmi26_gold/audit_0520_refresh')
v=json.loads((d/'versions.json').read_text(encoding='utf-8-sig'))
j=json.loads((d/'inventory.json').read_text())
with (d/'AUDIT.md').open('a',encoding='utf8') as f:
    f.write('\n| Source | Version | Code cells | Added vs K0 | Removed vs K0 |\n|---|---:|---:|---|---|\n')
    for x in j.values():
        s=x['slug']
        added=', '.join(f'`{z}`' for z in x['added'] if z) or '—'
        removed=', '.join(f'`{z}`' for z in x['removed'] if z) or '—'
        f.write(f'| [{s}](https://www.kaggle.com/code/{s}) | {v.get(s) or "—"} | {x["code"]} | {added} | {removed} |\n')
print(len(j), (d/'AUDIT.md').stat().st_size)
