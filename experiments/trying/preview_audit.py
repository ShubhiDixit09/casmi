# CPU audit of public previews only. Parent code and credits follow below.
import os, sys, subprocess, json
from pathlib import Path
audit_root = Path('/kaggle/working/v214_audit')
audit_root.mkdir(exist_ok=True)
wheel_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel_hits = sorted(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{wheel_tag}-*.whl'))
assert wheel_hits, 'Official RDKit wheel unavailable'
metric_site = audit_root / 'metric_site'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(metric_site), str(wheel_hits[0])], check=True)
worker = r'''
import csv, json, hashlib
from pathlib import Path
from functools import lru_cache
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
taut = rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=100000)
def identity(s):
    mol=Chem.MolFromSmiles(s)
    if mol is None: return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None
def source(slug):
    hits=[p for p in Path('/kaggle/input').rglob('submission.csv') if p.parent.name==slug]
    assert len(hits)==1, (slug, list(map(str,hits)))
    return hits[0]
def read(path):
    with path.open() as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['molecule_id','smiles'], reader.fieldnames
        rows=list(reader)
    assert len({r['molecule_id'] for r in rows})==len(rows)
    return {r['molecule_id']:r['smiles'].split(';') for r in rows}
p214,p215=source('casmi26-v214'),source('casmi26-v215')
a,b=read(p214),read(p215)
assert set(a)==set(b)
rows=[]
for mid, raw in a.items():
    aa,bb=[identity(x) for x in raw],[identity(x) for x in b[mid]]
    valid=set(aa)-{None}
    first=next((i+1 for i in range(max(len(aa),len(bb))) if (aa[i] if i<len(aa) else None)!=(bb[i] if i<len(bb) else None)),None)
    rows.append(dict(molecule_id=mid,count=len(raw),unique=len(valid),
        duplicates=len([x for x in aa if x])-len(valid),invalid=sum(x is None for x in aa),
        free_slots=max(0,25-len(valid)),placeholder=raw==['CCO'],
        agree1=aa[:1]==bb[:1],agree2=aa[:2]==bb[:2],agree3=aa[:3]==bb[:3],
        first_difference=first,new_v215=len(set(bb)-valid-{None})))
out=Path('/kaggle/working/v214_audit')
with (out/'molecule_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
active=[r for r in rows if not r['placeholder']]
summary=dict(rdkit=rdBase.rdkitVersion,total_rows=len(rows),active_preview_rows=len(active),
    placeholder_rows=sum(r['placeholder'] for r in rows),
    active_with_free_slots=sum(r['free_slots']>0 for r in active),
    active_duplicate_slots=sum(r['duplicates'] for r in active),
    active_invalid=sum(r['invalid'] for r in active),
    active_v215_new_identities=sum(r['new_v215'] for r in active),
    active_differences=sum(r['first_difference'] is not None for r in active),
    active_rank1_agreement=sum(r['agree1'] for r in active),
    active_rank2_prefix_agreement=sum(r['agree2'] for r in active),
    active_rank3_prefix_agreement=sum(r['agree3'] for r in active),
    inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [p214,p215]})
reserves={}
for name in ['vt_lists.json','eng_lists.json','pc_lists.json','analog_cands.json']:
    path=p214.parent/name
    if path.exists():
        obj=json.loads(path.read_text())
        sample=list(obj.items())[:1] if isinstance(obj,dict) else obj[:1]
        reserves[name]=dict(type=type(obj).__name__,length=len(obj),sample=str(sample)[:2500])
summary['reserve_schemas']=reserves
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
'''
(audit_root/'worker.py').write_text(worker)
audit_env = dict(os.environ, PYTHONPATH=str(metric_site))
subprocess.run([sys.executable, str(audit_root/'worker.py')], env=audit_env, check=True)
