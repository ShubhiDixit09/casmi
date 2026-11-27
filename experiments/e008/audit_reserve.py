"""Audit a fixed outside-parent reserve on an aligned panel. No fitting or submission."""
import csv
import json
import argparse
from pathlib import Path


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    out = {r['molecule_id']: r['smiles'] for r in rows}
    if len(out) != len(rows) or '' in out:
        raise ValueError('Missing or duplicate molecule IDs')
    return out


def splice(order, candidate):
    if candidate in order:
        return list(order)
    return ([order[0], candidate] + order[1:])[:25]


def audit(parent, source, ids, identity, labels=None, limit=12):
    if not ids or len(ids) != len(set(ids)) or limit < 1:
        raise ValueError('Invalid processed IDs or candidate cap')
    if not set(ids) <= parent.keys() or (labels is not None and set(ids) != set(labels)):
        raise ValueError('Labeled and processed IDs must align with the parent')
    details = []
    for mid in ids:
        order = [identity(s.strip()) for s in parent[mid].split(';') if s.strip()]
        if not 1 <= len(order) <= 25 or not all(order):
            raise ValueError(f'Invalid parent row {mid}')
        absent = {}
        listed = source.get(mid, {'smiles': []})['smiles']
        if not isinstance(listed, list):
            raise ValueError(f'Invalid source list for {mid}')
        for smi in listed:
            k = identity(smi)
            if k and k not in order:
                absent.setdefault(k, smi)
            if len(absent) == limit:
                break
        row = dict(molecule_id=mid, parent=order, reserve=absent, missing_source=mid not in source,
                   ambiguous_parent=len(set(order)) != len(order))
        if labels is not None:
            truths = {identity(s.strip()) for s in labels[mid].split(',') if s.strip()} - {None, ''}
            if not truths:
                raise ValueError(f'Invalid truth for {mid}')
            row['rr'] = next((1/i for i,k in enumerate(order, 1) if k in truths), 0)
            row['rescuable'] = not row['rr'] and not row['ambiguous_parent'] and bool(truths.intersection(absent))
        details.append(row)
    n = len(details)
    summary = dict(n=n, with_new=sum(bool(r['reserve']) for r in details),
                   missing_source=sum(r['missing_source'] for r in details),
                   parent_csv_rows=len(parent), duplicate_parent_rows=sum(r['ambiguous_parent'] for r in details))
    if labels is not None:
        hits = sum(bool(r['rescuable']) for r in details)
        summary.update(baseline_mrr=sum(r['rr'] for r in details)/n, misses=sum(r['rr']==0 for r in details),
                       rescuable=hits, optimistic_delta_rank2=hits*0.5/n)
    return summary, details


def main():
    from metric_adapter import identity
    parser = argparse.ArgumentParser()
    for name in ('parent', 'vt', 'ids', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    ids = args.ids.read_text().splitlines()
    summary, rows = audit(read_csv(args.parent), json.loads(args.vt.read_text()), ids, identity,
                          read_csv(args.labels) if args.labels else None)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'audit.json').write_text(json.dumps(summary, indent=2))
    (args.out/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(summary)


if __name__ == '__main__':
    main()
