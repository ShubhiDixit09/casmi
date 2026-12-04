# trying: preserve every parent's first correct-identity rank and fill only recovered slots.
import os, sys, subprocess
from pathlib import Path
import shutil
trying_root = Path('/kaggle/working')
shutil.copyfile(trying_root/'submission.csv', trying_root/'parent_submission.csv')
trying_site = trying_root/'trying_metric_site'
trying_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
trying_wheels = sorted(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{trying_tag}-*.whl'))
assert trying_wheels, 'Official identity wheel unavailable'
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(trying_site),str(trying_wheels[0])],check=True)
trying_worker = r'''
import csv,json,os
from pathlib import Path
from functools import lru_cache
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion=='2026.03.3'
root=Path('/kaggle/working')
canon=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=100000)
def identity(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(canon.Canonicalize(m))[:14] or None
with (root/'parent_submission.csv').open() as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames
    rows=list(reader)
assert fields==['molecule_id','smiles']
assert len({r['molecule_id'] for r in rows})==len(rows)
reserve_path=root/'vt_lists.json'
reserve=json.loads(reserve_path.read_text()) if reserve_path.exists() else {}
report=dict(rdkit=rdBase.rdkitVersion,rows=len(rows),changed=0,recovered_slots=0,added=0,identities_moved_down=0,fallback_rows=0)
for row in rows:
    original=row['smiles'].split(';')
    try:
        keys=[identity(s) for s in original]
        if None in keys or not 1<=len(keys)<=25:
            report['fallback_rows']+=1
            continue
        first={}
        result=[]
        for s,k in zip(original,keys):
            if k not in first:
                first[k]=len(result)+1
                result.append(s)
        recovered=len(original)-len(result)
        seen=set(first)
        r=reserve.get(row['molecule_id'],{})
        target=r.get('target') if isinstance(r,dict) else None
        extras=r.get('smiles',[]) if isinstance(r,dict) else []
        added=0
        for s in extras:
            if len(result)>=25: break
            k=identity(s)
            if not k or k in seen or not target: continue
            mass=rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s))
            if abs(mass-float(target))/float(target)*1e6>5: continue
            result.append(s)
            seen.add(k)
            added+=1
        after={}
        for i,s in enumerate(result,1):
            after.setdefault(identity(s),i)
        before={}
        for i,k in enumerate(keys,1):
            before.setdefault(k,i)
        assert all(k in after and after[k]<=rank for k,rank in before.items())
        assert len(result)<=25
        proposed=';'.join(result)
        if proposed!=row['smiles']:
            row['smiles']=proposed
            report['changed']+=1
            report['recovered_slots']+=recovered
            report['added']+=added
    except Exception:
        report['fallback_rows']+=1
tmp=root/'submission.trying.tmp.csv'
with tmp.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
with tmp.open() as f: assert list(csv.DictReader(f))==rows
os.replace(tmp,root/'submission.csv')
(root/'trying_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
'''
(trying_root/'trying_guard.py').write_text(trying_worker)
subprocess.run([sys.executable,str(trying_root/'trying_guard.py')],env=dict(os.environ,PYTHONPATH=str(trying_site)),check=True)
