from pathlib import Path
import ast,json,re
r=Path('casmi26_gold')
d=r/'sub_n1_0512_clean_stack'
n=json.loads((d/'notebook.ipynb').read_text())
j=json.loads((r/'teammate_job3a_oof_feature_producer/notebook.ipynb').read_text(encoding='utf-8-sig'))
s=''.join(j['cells'][1]['source'])
def extract(name):
    nodes=list(ast.walk(ast.parse(s)))
    return ast.get_source_segment(s,next(x for x in nodes if isinstance(x,ast.FunctionDef) and x.name==name))
tail=(r/'m57_facs_vs_sdr_cpu_cv/benchmark.py').read_text(encoding='utf-8-sig').split('def assess(')[0]
def nested(name):
    a=extract(name).splitlines()
    return '    '+a[0]+'\n'+'\n'.join(a[1:])
worker=tail+'\n'+extract('as_spec')+'''
def n1_sdr():
    import gc
    import torch
    import importlib.util
    assets=_pf_mount('dmitriigluzdov','casmi26-attributed-v4g-reproduction-assets','datasets')
    core=[p for p in assets.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts]
    if len(core)!=1:
        raise FileNotFoundError(f'Fold0 module candidates: {core}')
    sys.path.insert(0,str(core[0].parent.parent))
    from casmi import fpnet,chem
    fold=_pf_file(_pf_mount('dmitriigluzdov','casmi26-fold-safe-fpnet','datasets'),'fpnet_fold0.pt')
    vdir=_pf_file(_pf_mount('krishnaanchal','casmi26-simnp-scorer-450k-v3','notebooks'),'final_model.pt').parent
    checkpoint=vdir/'final_model.pt'
    if _pf_digest(checkpoint)!='4e77c66a952909638d0d514eccde2a4819623c2557257d4d80d4c7d6b307005a':
        raise ValueError('SimNP v3 pin mismatch')
    device='cuda' if torch.cuda.is_available() else 'cpu'
'''+nested('module')+'''
    features=module(vdir/'features.py','n1_v3_features')
    cfg=json.loads((vdir/'config_used.json').read_text())
    v3=module(vdir/'model.py','n1_v3_model').SpectrumCandidateModel(cfg)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    v3.load_state_dict(weights['state_dict'],strict=True)
    del weights
    v3.to(device).eval()
    net=fpnet.ModelBank([str(fold)],device=device)
    bits=np.load(_pf_file(fold.parent,'fp_bits.npy'))
'''+ '\n'.join(nested(k) for k in ['spectra','vector','nn_scores'])+'''
    work=Path('/kaggle/working')
    path=work/'submission.csv'
    frame=pd.read_csv(path,dtype=str,keep_default_na=False)
    spectra_frame=pd.read_parquet(work/'effective_query_spectra.parquet')
    groups={str(k):g for k,g in spectra_frame.groupby('molecule_id',sort=False)}
    revised=[]
    changed=0
    start=time.monotonic()
    for q,listing in frame[['molecule_id','smiles']].itertuples(index=False,name=None):
        old=listing.split(';') if listing else []
        g=groups.get(q)
        if len(old)<4 or len(old)!=len(set(old)) or g is None or time.monotonic()-start>600:
            revised.append(listing)
            continue
        items,records,_=spectra(g)
        if not items:
            revised.append(listing)
            continue
        scored={}
        mols=[]
        for sm in old[:25]:
            fp=chem.raw_fingerprint(sm)
            feat=features.structure(sm)
            if fp is not None and feat is not None:
                mols.append((sm,fp[bits],feat[-1]))
        if mols:
            labels,fp0,fp3=zip(*mols)
            z=np.asarray(fp0,dtype='float32') @ vector(items)
            v=nn_scores(records,fp3)
            scored=dict(zip(labels,zip(z,v)))
        new=order_tail(old,scored,'SDR',0.,0.,set(),{})
        if old[:1]!=new[:1] or set(old)!=set(new) or old[25:]!=new[25:]:
            raise ValueError(f'SDR ranks invalid for {q}')
        changed+=new!=old
        revised.append(';'.join(new))
    tmp=work/'n1_sdr.tmp'
    frame.assign(smiles=revised).to_csv(tmp,index=False)
    os.replace(tmp,path)
    del net,v3
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'[n1-sdr] changed={changed} rank1_changed=0 secs={time.monotonic()-start:.2f}',flush=True)

try:
    n1_sdr()
except Exception as error:
    if not _vt_rerun:
        raise
    print(f'[n1-sdr] retained upstream CSV: {error}',flush=True)
'''
compile(worker,'<n1-sdr>','exec')
i=next(i for i,c in enumerate(n['cells']) if 'if not _vt_rerun:\n    _smoke_submission' in ''.join(c['source']))
n['cells'].insert(i,dict(cell_type='code',metadata={},source=worker,execution_count=None,outputs=[]))
p=d/'kernel-metadata.json';m=json.loads(p.read_text())
v='krishnaanchal/casmi26-simnp-scorer-450k-v3'
if v not in m['kernel_sources']:m['kernel_sources'].append(v)
p.write_text(json.dumps(m,indent=2))
(d/'notebook.ipynb').write_text(json.dumps(n))
p=r/'exec62_n1_preflight/kernel-metadata.json';pm=json.loads(p.read_text())
pm['kernel_sources']=m['kernel_sources'];p.write_text(json.dumps(pm,indent=2))
p=r/'exec62_n1_preflight/notebook.ipynb';pn=json.loads(p.read_text())
s=pn['cells'][0]['source']
s=s.replace('elapsed=time.monotonic()-_pf_start',"""_pf_v3=_pf_file(_pf_mount('krishnaanchal','casmi26-simnp-scorer-450k-v3','notebooks'),'final_model.pt')
if _pf_digest(_pf_v3)!='4e77c66a952909638d0d514eccde2a4819623c2557257d4d80d4c7d6b307005a':
    raise ValueError('SimNP v3 pin mismatch')
_pf_file(_pf_mount('dmitriigluzdov','casmi26-fold-safe-fpnet','datasets'),'fpnet_fold0.pt')
elapsed=time.monotonic()-_pf_start""")
compile(s,'<preflight>', 'exec')
pn['cells'][0]['source']=s;p.write_text(json.dumps(pn))
print('N1 SDR and CPU preflight syntax PASS')
