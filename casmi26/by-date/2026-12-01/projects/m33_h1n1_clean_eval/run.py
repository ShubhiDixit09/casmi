import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
START=time.monotonic()
DEADLINE=START+360
ASSETS='casmi26-attributed-v4g-reproduction-assets'
GL_SHA='9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'
PROTON=1.007276
POS={'[M+H]+','[M+Na]+','[M+NH4]+','[M-H2O+H]+'}

def found(name,*parts):
    hits=sorted(p for p in ROOT.rglob(name) if all(s in p.parts for s in parts))
    if len(hits)!=1:
        raise RuntimeError(f'Expected one {name} in {parts}: {hits}')
    return hits[0]

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check_checkpoints(pkg,names):
    manifest=json.loads((pkg/'MANIFEST.json').read_text())
    for name in names:
        record=manifest['files'][name]
        expected=record['sha256'] if isinstance(record,dict) else record
        assert sha(pkg/name)==expected,(pkg,name)
        print(f'M33|PIN|{pkg.name}|{name}|{expected}',flush=True)

def as_spec(row):
    ce=np.asarray(row.collision_energy_ev if row.collision_energy_ev is not None else [],float).reshape(-1)
    ce=ce[np.isfinite(ce)]
    mz,it=np.asarray(row.ms2_mzs,float),np.asarray(row.ms2_normalized_intensities,float)
    ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    return dict(mz=mz[ok].tolist(),it=it[ok].tolist(),prec=float(row.precursor_mz),
                adduct=row.adduct,mode='positive',ce_ev=ce.tolist(),
                instrument='timsTOF',instrument_type='timsTOF')

def gl_input(specs):
    real=[s for s in specs if s['adduct']=='[M+H]+']
    if real:
        return real
    result=[]
    for s in specs:
        p=s['prec']
        if s['adduct']=='[M+NH4]+':
            prec=p-18.033823+PROTON
            cut=prec-1.5
        elif s['adduct']=='[M-H2O+H]+':
            prec=p+18.010565
            cut=p-1.5
        else:
            continue
        keep=[(m,i) for m,i in zip(s['mz'],s['it']) if m<cut]
        if keep and any(i>0 for _,i in keep):
            result.append(dict(s,prec=prec,adduct='[M+H]+',
                               mz=[m for m,_ in keep],it=[i for _,i in keep]))
    return result

def same_formula_isomer_rerank(row, ice, gl, w, lock1):
    order=np.arange(len(row['keys']))
    for group in row['groups']:
        ids=[i for i in group if (not lock1 or i!=0)
             and all(isinstance(x.get(row['smiles'][i]),(float,int))
                     and math.isfinite(x[row['smiles'][i]]) for x in (ice,gl))]
        if len(ids)<2:
            continue
        a,b=[np.array([x[row['smiles'][i]] for i in ids]) for x in (ice,gl)]
        z=lambda v:(v-v.mean())/max(float(v.std()),1e-8)
        score=1/(np.asarray(ids)+1)+w*(.5*z(a)+.5*z(b))
        order[ids]=np.asarray(ids)[np.argsort(-score,kind='stable')]
    return order

def launch_model(kind,pkg,runner,requests,site,wheels,budget):
    if not requests:
        return {},{}
    inp,out=WORK/f'{kind}_in.json',WORK/f'{kind}_out.json'
    inp.write_text(json.dumps(requests,allow_nan=False))
    args=[sys.executable,str(runner),str(pkg),str(inp),str(out),'--device','cuda',
          '--site',str(site),'--budget',str(budget),'--threads','2','--chunk-jobs','192','--any-rdkit']
    if kind=='gl':
        args+=['--wheels',str(wheels)]
    process=subprocess.run(args,check=False,capture_output=True,text=True,
                           timeout=max(1,min(budget+20,DEADLINE-time.monotonic()-1)))
    if process.returncode or not out.exists():
        raise RuntimeError(f'{kind} rc={process.returncode} {process.stdout[-500:]} {process.stderr[-1000:]}')
    meta=json.loads(Path(str(out)+'.meta.json').read_text())
    if meta.get('status') not in {'ok','partial','budget','budget reached'}:
        raise RuntimeError(f'{kind} metadata status={meta.get("status")}: {str(meta.get("errors"))[-1000:]}')
    return json.loads(out.read_text()),meta

def simulator_rdkit_wheel(pkg):
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*')))
    external = sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix('.ice')
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == '2025.3.6' and compatible.intersection(tags):
            return path
    raise FileNotFoundError(
        f'RDKit 2025.3.6 wheel compatible with Python {sys.version_info.major}.{sys.version_info.minor} '
        f'and this platform is required for ICEBERG/GLACIER; candidates: {bundled + external}')

def _claw_preseed_site(pkg, site):
    import glob as _g, os as _o, shutil as _s, subprocess as _sp, sys as _sys
    srcs = sorted(_g.glob(_o.path.join(pkg, 'wheels', '*.whl.ice')) +
                  _g.glob(_o.path.join(pkg, 'wheels', '*.whl')))
    # install everything EXCEPT the cp-tag-mismatched rdkit
    keep = [w for w in srcs if not _o.path.basename(w).lower().startswith('rdkit')]
    dropped = [_o.path.basename(w) for w in srcs if w not in keep]
    new = [simulator_rdkit_wheel(pkg)]
    keep = keep + new[:1]
    _o.makedirs(site, exist_ok=True)
    wdir = _o.path.join(site, '.wheels')
    _o.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = _o.path.join(wdir, _o.path.basename(w)[:-4] if w.endswith('.ice') else _o.path.basename(w))
        _s.copyfile(w, dst)
        whl.append(dst)
    r = _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                 '--no-compile', '--disable-pip-version-check', '--upgrade', '--target', site] + whl,
                stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True)
    print('[claw] site preseed rc', r.returncode, (r.stdout or '')[-400:], flush=True)
    if r.returncode != 0:
        raise RuntimeError('claw preseed pip failed: ' + (r.stdout or '')[-600:])
    _s.rmtree(wdir, ignore_errors=True)
    # the marker MUST equal exactly what install_site() derives from the PACKAGE list
    want = '\n'.join(_o.path.basename(w) for w in srcs)
    with open(_o.path.join(site, '.ice_site_ok'), 'w') as f:
        f.write(want)
    print('[claw] site ready; substituted', dropped, '->', [_o.path.basename(w) for w in new[:1]], flush=True)
    return want

def run():
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch
    assert torch.cuda.is_available()
    tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel=next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True,timeout=35)
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    ir=found('ice_runner.py',ASSETS,'casmi26-iceberg')
    gr=found('gl_runner.py',ASSETS,'casmi26-glacier')
    ice,gl=ir.parent,gr.parent
    check_checkpoints(ice,['ckpt/gen.pt','ckpt/inten.pt'])
    assert sha(gl/'ckpt/glacier.pt')==GL_SHA
    print(f'M33|PIN|GLACIER|{GL_SHA}',flush=True)
    wheels=ice/'wheels'
    site='/kaggle/working/ice_site'
    ICE_PKG=str(ice)
    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')
    sys.path.insert(0,ICE_PKG)
    import fuse as ice_fuse
    p=found('pool_meta.parquet',ASSETS,'casmi26-v2-pool')
    st=pd.read_parquet(p.with_name('train_structs.parquet'),columns=['inchikey14','key','smiles'])
    pc=pd.read_parquet(found('main_candidates.parquet','casmi26-natural-product-panel-benchmark'))
    aliases=dict(zip(st.inchikey14,st.key));smiles=dict(zip(st.key,st.smiles));smiles.update(zip(st.inchikey14,st.smiles))
    wanted=set(pc.candidate_key)-set(smiles)
    pmeta=pd.read_parquet(p,columns=['key','smiles'])
    rows=pmeta[pmeta.key.isin(wanted)]
    smiles.update(zip(rows.key,rows.smiles))
    train=found('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
    names=['inchikey14','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    source=pd.read_parquet(train,columns=names,filters=[('ingest_lib','=','enveda-np-examples'),('adduct','in',sorted(POS))])
    spectra={}
    for r in source.itertuples(index=False):
        if not np.isfinite(r.precursor_mz) or r.precursor_mz<=0:
            continue
        s=as_spec(r)
        if not s['mz']:
            continue
        k=aliases.get(r.inchikey14,r.inchikey14)
        g=spectra.setdefault(k,{})
        if r.adduct not in g or len(s['mz'])>len(g[r.adduct]['mz']):
            g[r.adduct]=s
    modes={'structure_in_pool_no_reference':'PANEL_POS_IN_POOL','structure_removed_from_pool':'PANEL_POS_REMOVED'}
    modes.update({'reference_in_other_libraries':'NP_POS'})
    panels={name:[] for name in modes.values()}
    formula={}
    for (mode,key), g in pc[pc.scenario.isin(modes)].groupby(['scenario','molecule'],sort=True):
        spec=spectra.get(aliases.get(key,key))
        if not spec:
            continue
        keys=g.sort_values('rank').loc[lambda z:z['rank']<=25,'candidate_key'].tolist()
        smis=[smiles.get(k) for k in keys]
        groups={}
        for i,sm in enumerate(smis):
            if not isinstance(sm,str):
                continue
            if sm not in formula:
                mol=Chem.MolFromSmiles(sm)
                formula[sm]=rdMolDescriptors.CalcMolFormula(mol) if mol else None
            if formula[sm]:
                groups.setdefault(formula[sm],[]).append(i)
        groups=[g for g in groups.values() if len(g)>=2]
        panels[modes[mode]].append(dict(key=key,truth=aliases.get(key,key),spec=spec,keys=keys,smiles=smis,groups=groups))
    if len(panels['NP_POS'])!=210:
        panels.pop('NP_POS')
        print('M33|NOTE|using labeled positive panels; separate n=210 top-25 cohort unavailable',flush=True)
    donor={}
    for k,s in spectra.items():
        donor.setdefault(tuple(sorted(s)),[]).append(k)
    blank=dict(ice=[],gl=[])
    n_tasks=0
    for cohort,rows in panels.items():
        for i,row in enumerate(rows):
            row['id']=f'{cohort}_{i}'
            cands=list(dict.fromkeys(row['smiles'][j] for g in row['groups'] for j in g))
            if not cands:
                continue
            spec=row['spec'];key=aliases.get(row['key'],row['key'])
            peers=donor.get(tuple(sorted(spec)),[])
            other=next((k for k in peers if k!=key),None)
            if other is None:
                continue
            n_tasks+=1
            for tag,sp in [('',spec),('_blind',spectra[other])]:
                ics=[s for a,s in sp.items() if a in ('[M+H]+','[M+Na]+')]
                gs=gl_input(list(sp.values()))
                for model,ss in [('ice',ics),('gl',gs)]:
                    if ss:
                        blank[model].append(dict(mid=row['id']+tag,cands=cands,spectra=ss))
    assert n_tasks>0
    begin=time.monotonic()
    ice_budget=min(120,max(15,(DEADLINE-begin-65)/2))
    a=ice_fuse.run_ice(ICE_PKG,blank['ice'],workdir=str(WORK/'ice_work'),device='cuda',
                       budget_s=ice_budget,site='/kaggle/working/ice_site',
                       grace_s=12,extra_args=['--any-rdkit','--chunk-jobs','192','--threads','2'])
    am=json.loads((WORK/'ice_work/ice_out.json.meta.json').read_text())
    a=a or {}
    b,bm=launch_model('gl',gl,gr,blank['gl'],site,wheels,min(120,max(10,DEADLINE-time.monotonic()-15)))
    def usable(x): return any(isinstance(v,(float,int)) and math.isfinite(v) for v in x.values())
    paired=sum(usable(a.get(row['id'],{})) and usable(b.get(row['id'],{})) and usable(a.get(row['id']+'_blind',{})) and usable(b.get(row['id']+'_blind',{})) for rows in panels.values() for row in rows)
    if not am.get('n_mols_scored') or not bm.get('n_mols_scored') or not paired:
        raise RuntimeError(f'No physics coverage: ICE={am.get("log_tail")} GL={bm.get("log_tail")}')
    ms=1000*(time.monotonic()-begin)/n_tasks
    print(f'M33|COVERAGE|paired_requests={n_tasks}|ice={am.get("n_mols_scored")}|gl={bm.get("n_mols_scored")}|ms_per_mol={ms:.2f}',flush=True)
    rng=np.random.default_rng(20261201)
    for cohort,rows in panels.items():
        assert rows and len({row['key'] for row in rows})==len(rows)
        resample=rng.integers(0,len(rows),size=(1000,len(rows)))
        for lock in (0,1):
            fields=[]
            for w_phys in (.15,.25,.40):
                base_rr=[]; real_rr=[]; blind_rr=[]
                r1base=[]; r1real=[]; moved=0
                for row in rows:
                    k=row['id']; keys=np.asarray(row['keys'],object)
                    truth=np.isin(keys,[row['key'],row['truth']])
                    idx=np.arange(len(keys))
                    real=same_formula_isomer_rerank(row,a.get(k,{}),b.get(k,{}),w_phys,lock)
                    blind=same_formula_isomer_rerank(row,a.get(k+'_blind',{}),b.get(k+'_blind',{}),w_phys,lock)
                    moved+=int(not np.array_equal(real,idx))
                    def rr(order):
                        hit=np.flatnonzero(truth[order])
                        return 1/(int(hit[0])+1) if len(hit) else 0.
                    base_rr.append(rr(idx));real_rr.append(rr(real));blind_rr.append(rr(blind))
                    r1base.append(bool(len(idx) and truth[idx[0]]));r1real.append(bool(len(real) and truth[real[0]]))
                resc=sum(not x and y for x,y in zip(r1base,r1real))
                dmg=sum(x and not y for x,y in zip(r1base,r1real))
                dif=np.asarray(real_rr)-np.asarray(base_rr)
                lo,hi=np.quantile(dif[resample].mean(axis=1),[.025,.975])
                fields.append(f'w{w_phys:.2f}=paired_boot95_lo:{lo:.6f},paired_boot95_hi:{hi:.6f},mrr:{np.mean(real_rr):.6f},blind:{np.mean(blind_rr):.6f},delta:{np.mean(real_rr)-np.mean(blind_rr):.6f},resc:{resc},dmg:{dmg},moved:{moved}')
            print(f'M33|H1N1|cohort={cohort}|n={len(rows)}|lock1={lock}|base_mrr={np.mean(base_rr):.6f}|ms_per_mol={ms:.2f}|'+ '|'.join(fields),flush=True)
    assert time.monotonic()<=DEADLINE

try:
    run()
except Exception as exc:
    print(f'M33|ERROR|{type(exc).__name__}|{str(exc)[:1200]}',flush=True)
    raise

