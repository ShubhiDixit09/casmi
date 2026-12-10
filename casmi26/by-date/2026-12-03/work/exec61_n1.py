import ast,base64,gzip,hashlib,json,re
from pathlib import Path
r=Path('casmi26_gold')
d=r/'sub_n1_0512_clean_stack';d.mkdir(exist_ok=True)
p=r/'sub_m1_v5_fiora_runtime'
n=json.loads((p/'notebook.ipynb').read_text(encoding='utf-8-sig'))
def src(i):return ''.join(n['cells'][i]['source'])
pin=re.search(r"FROZEN_B64\s*=\s*'([^']+)'",src(0))[1]
if hashlib.sha256(pin.encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':raise ValueError('Frozen mismatch')
outer=src(54)
w=Path('work/exec61_m1_worker.py').read_text(encoding='utf8')
w=w.replace('if r.molecule_id in neg or not math.isfinite(r.precursor_mz):','if not math.isfinite(r.precursor_mz):').replace('>= .80','>= .90').replace(".20 if r['lock'] else .25","1.00").replace("    assert not high and not changes.keys() & neg","    if high: raise ValueError('Protected H1N1 rank changed')").replace('rank1_changed_lt80','rank1_changed_lt90').replace('rank1_changed_ge80','rank1_changed_ge90').replace(' negative_changed=0',' dual_enabled=1')
w=w.replace('        assert sha(pkg/name)==expected,(pkg,name)','        if sha(pkg/name)!=expected: raise ValueError(f"Checkpoint hash mismatch {pkg/name}")')
for x in ast.walk(ast.parse(outer)):
    if isinstance(x,ast.Constant) and isinstance(x.value,str) and len(x.value)>500:
        try:gzip.decompress(base64.b64decode(x.value))
        except Exception:continue
        outer=outer.replace(x.value,base64.b64encode(gzip.compress(w.encode(),mtime=0)).decode())
        break
compile(w,'<h1n1-worker>','exec')
n['cells'][54]['source']=outer
base=json.loads((r/'exec60_formula/notebook.ipynb').read_text())
s=base['cells'][1]['source']
tree=ast.parse(s)
start=next(x for x in tree.body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='MAX_QUERIES')
end=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='evidence_order')
helper='\n'.join(s.splitlines()[start.lineno-1:end.end_lineno])
overlay='''
def n1_clean_tail():
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    work=Path('/kaggle/working')
    source=work/'submission.csv'
    incoming=pd.read_csv(source,dtype=str,keep_default_na=False)
    raw=pd.read_parquet(Path(COMP)/'test.parquet',columns=['molecule_id','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities'])
    evidence=pd.read_parquet(work/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
    library=evidence.groupby(evidence.molecule_id.astype(str)).library_max.max().to_dict()
    groups={str(k):g for k,g in raw.groupby('molecule_id')}
    rows=[]
    start=time.monotonic()
    for q,listing in incoming[['molecule_id','smiles']].itertuples(index=False,name=None):
        g=groups.get(q)
        if g is None or time.monotonic()-start>900:
            rows.append(listing)
            continue
        candidates=[x for x in listing.split(';') if x][:25]
        if library.get(q,float('inf'))<.90 and candidates:
            scores,strength=nlc_scores(_nlc_spectra(g),candidates)
            if scores is not None:
                candidates,_=nlc_rerank(candidates,scores,strength,protect=True)
        g=g[g.adduct.isin(('[M+H]+','[M-H]-'))]
        if len(g) and candidates:
            scan=g.iloc[0]
            neutral=float(scan.precursor_mz)-(1.007276 if scan.adduct=='[M+H]+' else -1.007276)
            mols=[Chem.MolFromSmiles(x) for x in candidates]
            fs=[rdMolDescriptors.CalcMolFormula(m) if m is not None else '' for m in mols]
            candidates=[candidates[i] for i in evidence_order(fs,neutral)]
        rows.append(';'.join(candidates))
    out=incoming.assign(smiles=rows)
    temp=work/'n1_clean.tmp.csv'
    out.to_csv(temp,index=False)
    os.replace(temp,source)
    print(f'[n1-clean] rows={len(out)} secs={time.monotonic()-start:.2f}',flush=True)

try:
    n1_clean_tail()
except Exception as error:
    print(f'[n1-clean] retained upstream CSV: {error}',flush=True)
    if not _vt_rerun:
        raise
'''
n['cells'].insert(54,dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=helper+'\n'+overlay))
for c in n['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<n1>','exec')
n['metadata']['kernelspec']={'name':'python3','language':'python','display_name':'Python 3'}
(d/'notebook.ipynb').write_text(json.dumps(n),encoding='utf8')
m=json.loads((p/'kernel-metadata.json').read_text(encoding='utf-8-sig'))
m.update(id='krishnaanchal/casmi26-sub-n1-0512-clean-stack',title='casmi26-sub-n1-0512-clean-stack')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print('N1 DRAFT SYNTAX_PASS frozen_sha=PASS python3 datasets',len(m['dataset_sources']),'kernels',len(m['kernel_sources']))
