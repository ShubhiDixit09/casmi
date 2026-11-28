"""CPU/offline saved-output audit. Never creates a competition submission.
Credits: E008 handoff, Ishan Karnick's virtual tier, Koushik Rudra's KMAX arm.
"""
from pathlib import Path
import csv,json,hashlib,sys,time,importlib.util
from itertools import combinations
from functools import lru_cache
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
import importlib.metadata,subprocess
T0=time.monotonic()
ROOT=Path('/kaggle/input'); OUT=Path('/kaggle/working/e008'); OUT.mkdir(exist_ok=True)
try: version=importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError: version=None
if version!='2026.3.3':
    wheels=[p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if parse_wheel_filename(p.name)[3].intersection(sys_tags())]
    if len(wheels)!=1: raise RuntimeError(f'Expected one compatible official wheel: {wheels}')
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheels[0])],check=True)
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
assert rdBase.rdkitVersion=='2026.03.3'
RDLogger.DisableLog('rdApp.warning'); TAUT=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=100000)
def identity(s):
    m=Chem.MolFromSmiles(s)
    if m is None: raise ValueError('Invalid structure')
    Chem.RemoveStereochemistry(m)
    k=Chem.MolToInchiKey(TAUT.Canonicalize(m))
    if not k: raise ValueError('No official identity')
    return k.split('-')[0]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(newline='') as f: a=list(csv.DictReader(f))
    if any(set(r)!={'molecule_id','smiles'} for r in a): raise ValueError('Schema')
    d={r['molecule_id']:r['smiles'] for r in a}
    assert len(a)==len(d) and all(d)
    return d
def keys(s): return [identity(x.strip()) for x in s.split(';') if x.strip()]
SOURCES={
 'control0510':('krishnaanchal/lb-0-51-casmi2-kmax-1',374873330),
 'starter':('krishnaanchal/enveda-casmi26-starter-notebook',373464620),
 'analog':('ozertuu/0-509-casmi26-gold-baseline-analog-ranker',373647432),
}
required=['submission.csv','submission_before_vt.csv','vt_lists.json','submission_pre_apex_extlib.csv','submission_pre_uniq.csv','frozen_candidate_evidence.parquet']
inventory={}; cache={}; counts=[]
for name,(slug,version) in SOURCES.items():
    folder=ROOT/'notebooks'/slug
    if not folder.is_dir(): raise RuntimeError(f'Missing explicit mount {folder}')
    found={f:list(folder.rglob(f)) for f in required}
    if any(len(v)>1 for v in found.values()): raise ValueError('Ambiguous stage files')
    hashes={f:sha(v[0]) for f,v in found.items() if v}
    stage_receipts={}
    for receipt_name in ['execution_receipt.json','v43_execution_receipt.json','uniq_audit.json']:
        hits=list(folder.rglob(receipt_name))
        if len(hits)==1:
            try: stage_receipts[receipt_name]=json.loads(hits[0].read_text())
            except (ValueError,OSError): pass
    parent=rows(found['submission.csv'][0]) if found['submission.csv'] else {}; before=rows(found['submission_before_vt.csv'][0]) if found['submission_before_vt.csv'] else {}
    vt=json.loads(found['vt_lists.json'][0].read_text()) if found['vt_lists.json'] else {}
    dummy=';'.join('C'+'C'*i+'O' for i in range(25))
    dummy_ids={m for m,s in before.items() if s==dummy}
    missing=[f for f,v in found.items() if not v]
    # A VT computation alone is not proof of an executed parent pipeline.
    real=set(vt)&set(parent)&set(before)-dummy_ids
    if missing: real=set()
    details=[]; merge_parity={}; corefiles=list(folder.rglob('vt_core.py'))
    if corefiles:
        spec=importlib.util.spec_from_file_location('vt_'+name,corefiles[0]);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
        rule=dict(mode='score',c=1.0,c1=1.5,pmin=1,kmax=1 if name=='control0510' else 10,strat='notrestpos',fill=[3,8],cmp1=True)
    for mid,d in vt.items():
        if mid not in parent: continue  # absent donor predictions have zero comparison coverage
        order=keys(parent[mid]); assert 1<=len(order)<=25
        reserve={}
        for s in d['smiles']:
            k=identity(s)
            if k not in order: reserve.setdefault(k,s)
            if len(reserve)==12: break
        rec=dict(molecule_id=mid,official_parent_keys=order,reserve=reserve,
                 vt_candidates=len(d['smiles']),neural_scores=len(d.get('sn',[])),
                 parent_duplicate_keys=len(order)-len(set(order)),real_full_path=mid in real)
        details.append(rec)
        if corefiles and mid in before and name in ('control0510','original0509'):
            merge_parity[mid]=core.merge(before[mid].split(';'),d,rule)==parent[mid].split(';')
        counts.append(dict(source=name,molecule_id=mid,candidates=len(d['smiles']),scores=len(d.get('sn',[])),new=len(reserve),full_path=mid in real))
    report=dict(script_version=version,mount=str(folder),mount_binding='Exact kernelVersion recorded by Kaggle editor',
      csv_rows=len(parent),vt_records=len(vt),dummy_before_vt_rows=len(dummy_ids),
      real_full_path_ids=sorted(real),missing_required_stages=missing,input_sha256=hashes,
      stage_receipts=stage_receipts,preview_only=True,preview_with_new_candidates=sum(bool(r['reserve']) for r in details),
      preview_new_candidates_capped=sum(len(r['reserve']) for r in details),
      preview_merge_matches=sum(merge_parity.values()),preview_merge_compared=len(merge_parity),
      mrr=None,recoverable_correct=None,optimistic_delta_rank2=None,
      exclusions='Placeholder base rows and missing full-path stage evidence excluded from labeled opportunity and donor evaluation')
    inventory[name]=report;cache[name]=(parent,vt,real)
    print(name,json.dumps(report),flush=True)
    (OUT/(name+'_reserve.json')).write_text(json.dumps(details,indent=2))
comparison=[]
for a,b in combinations(SOURCES,2):
    pa,va,ra=cache[a];pb,vb,rb=cache[b]; common=sorted(ra&rb)
    r=dict(a=a,b=b,real_common=len(common),top1_agreement=None,jaccard5=None,jaccard25=None,new_correct=None)
    if common:
        ka={m:keys(pa[m]) for m in common};kb={m:keys(pb[m]) for m in common}
        r['top1_agreement']=sum(ka[m][0]==kb[m][0] for m in common)/len(common)
        for k in [5,25]:
            r['jaccard'+str(k)]=sum(len(set(ka[m][:k])&set(kb[m][:k]))/len(set(ka[m][:k])|set(kb[m][:k])) for m in common)/len(common)
    comparison.append(r)
report=dict(control_version=374873330,rdkit=rdBase.rdkitVersion,accelerator='CPU',
    inventories=inventory,donor_overlap=comparison,development_headroom=None,
    headroom_status='Requires labeled full-parent replay; preview placeholders cannot measure it',
    outcome='INVENTORY_ONLY_NOT_QUALIFIED',elapsed_seconds=time.monotonic()-T0)
(OUT/'e008_inventory.json').write_text(json.dumps(report,indent=2))
with (OUT/'reserve_counts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(counts[0]) if counts else ['source','molecule_id','candidates','scores','new','full_path']);w.writeheader();w.writerows(counts)
print(json.dumps(report,indent=2))
