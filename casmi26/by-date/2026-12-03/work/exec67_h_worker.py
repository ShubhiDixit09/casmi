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
        if sha(pkg/name)!=expected: raise ValueError(f"Checkpoint hash mismatch {pkg/name}")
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

def overlay(session_start, rerun):
    import gc
    from functools import lru_cache
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    global DEADLINE
    start = time.monotonic()
    elapsed = time.time()-session_start
    if elapsed > 8.4*3600:
        print('[h1n1-pos] skipped: session elapsed >8.4h',flush=True)
        return
    DEADLINE = start+min(1500,8.85*3600-elapsed)
    ice = found('ice_runner.py',ASSETS,'casmi26-iceberg').parent
    gr = found('gl_runner.py',ASSETS,'casmi26-glacier')
    gl = gr.parent
    check_checkpoints(ice,['ckpt/gen.pt','ckpt/inten.pt'])
    if sha(gl/'ckpt/glacier.pt') != GL_SHA:
        raise RuntimeError('GLACIER SHA256 mismatch')
    print('[h1n1-pos] ICE+GL SHA256=PASS',flush=True)
    path = WORK/'submission.csv'
    frame = pd.read_csv(path,dtype=str,keep_default_na=False)
    evidence = pd.read_parquet(WORK/'frozen_candidate_evidence.parquet',
                               columns=['molecule_id','processed','library_max'])
    eligible = evidence[evidence.processed].groupby('molecule_id').library_max.max()
    test = found('test.parquet','enveda-CASMI26-molecule-id-mass-spectra')
    all_polarity = pd.read_parquet(test,columns=['molecule_id','adduct','ionization_mode'])
    neg = set(all_polarity.loc[all_polarity.adduct.astype(str).str.endswith('-')
               | all_polarity.ionization_mode.astype(str).str.lower().isin(['negative','neg','-1','-']),
               'molecule_id'].astype(str))
    spectra = pd.read_parquet(WORK/'effective_query_spectra.parquet')
    spectra.molecule_id = spectra.molecule_id.astype(str)
    spectra = spectra[spectra.molecule_id.isin(eligible.index.astype(str)) & spectra.adduct.isin(POS)]
    q = {}
    for r in spectra.itertuples(index=False):
        if not math.isfinite(r.precursor_mz):
            continue
        ce = getattr(r,'collision_energy_ev',[])
        ce = np.asarray(ce,dtype=float).reshape(-1)
        mz,it = np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
        keep = np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
        if keep.sum() >= 3:
            spec = dict(mz=mz[keep].tolist(),it=it[keep].tolist(),prec=float(r.precursor_mz),
                        adduct=r.adduct,mode='positive',ce_ev=ce[np.isfinite(ce)].tolist(),
                        instrument='timsTOF',instrument_type='timsTOF')
            q.setdefault(r.molecule_id,[]).append(spec)

    @lru_cache(maxsize=15000)
    def formula(s):
        mol = Chem.MolFromSmiles(s)
        return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None

    requests_ice, requests_gl, rows = [], [], {}
    for r in frame.itertuples(index=False):
        mid = r.molecule_id
        if mid not in q or mid not in eligible:
            continue
        lock = float(eligible[mid]) >= .90
        smis = [s for s in r.smiles.split(';') if s][:25]
        groups = {}
        for i,s in enumerate(smis):
            form = formula(s)
            if form and (i or not lock):
                groups.setdefault(form,[]).append(i)
        groups = [g for g in groups.values() if len(g)>=2]
        ice_specs = [s for s in q[mid] if s['adduct'] in ('[M+H]+','[M+Na]+')]
        gl_specs = gl_input(q[mid])
        if not groups or not ice_specs or not gl_specs:
            continue
        decoys = [smis[i] for g in groups for i in g]
        requests_ice.append(dict(mid=mid,cands=decoys,spectra=ice_specs))
        requests_gl.append(dict(mid=mid,cands=decoys,spectra=gl_specs))
        rows[mid] = dict(smiles=smis,keys=smis,groups=groups,lock=lock)
    if not rows:
        raise RuntimeError('No positive same-formula groups with paired adduct coverage')

    site = str(WORK/'m1_ice_site')
    _claw_preseed_site(str(ice),site)
    sys.path.insert(0,str(ice))
    import fuse as ice_fuse
    ice_budget = max(1,int((DEADLINE-time.monotonic()-60)/2))
    a = ice_fuse.run_ice(str(ice),requests_ice,workdir=str(WORK/'m1_ice_work'),device='cuda',
                        budget_s=ice_budget,site=site,grace_s=20,extra_args=['--any-rdkit']) or {}
    gl_budget = int(DEADLINE-time.monotonic()-30)
    if gl_budget <= 0:
        raise TimeoutError('No GLACIER budget after ICEBERG')
    b,_ = launch_model('gl',gl,gr,requests_gl,site,ice/'wheels',gl_budget)
    cache = WORK/'s2_h1n1_cosines.json'
    cache.write_text(json.dumps({'ice':a,'glacier':b},allow_nan=True))
    changes, low, high, covered = {}, 0, 0, 0
    for mid,r in rows.items():
        scores = a.get(mid,{}), b.get(mid,{})
        if not any(sum(all(isinstance(x.get(r['smiles'][i]),(float,int)) and
                            math.isfinite(x[r['smiles'][i]]) for x in scores) for i in g)>=2
                   for g in r['groups']):
            continue
        covered += 1
        rank = same_formula_isomer_rerank(r,*scores,1.00,r['lock'])
        if rank[0] != 0:
            if r['lock']:
                high += 1
            else:
                low += 1
        if any(i!=j for i,j in enumerate(rank)):
            changes[mid]=';'.join(r['smiles'][j] for j in rank)
    if not covered:
        raise RuntimeError('No same-formula groups had paired finite scores')
    if high: raise ValueError('Protected H1N1 rank changed')
    del a,b
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    if time.monotonic() > DEADLINE:
        raise TimeoutError('H1N1 wall guard exceeded')
    if changes:
        frame['smiles'] = [changes.get(mid,smiles) for mid,smiles in frame.itertuples(index=False,name=None)]
        temp = path.with_suffix('.h1n1.tmp')
        frame.to_csv(temp,index=False)
        os.replace(temp,path)
    print(f'[h1n1-pos] n_groups={sum(len(r["groups"]) for r in rows.values())} paired_rows={covered}'
          f' n_changed={len(changes)} rank1_changed_lt90={low} rank1_changed_ge90={high}'
          f' dual_enabled=1 secs={time.monotonic()-start:.2f}',flush=True)


try:
    overlay(SESSION_START,RERUN)
except Exception as exc:
    if not RERUN:
        raise
    print(f'[h1n1-pos] fallback {type(exc).__name__}: {exc}',flush=True)
