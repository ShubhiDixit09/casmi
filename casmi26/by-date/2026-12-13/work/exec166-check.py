# Cell 34: GNPS_CC0 EXT_R1_STRICT Post-Hook
import csv
import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

def cosine(a,b):
    import bisect
    am, ai = a
    bm, bi = b
    edges=[]
    for i,m in enumerate(am):
        tol=max(.02,m*20e-6)
        for j in range(bisect.bisect_left(bm,m-tol),bisect.bisect_right(bm,m+tol)):
            edges.append((ai[i]*bi[j],i,j))
    used_a=set()
    used_b=set()
    total=0.
    for w,i,j in sorted(edges,reverse=True):
        if i not in used_a and j not in used_b:
            total+=w
            used_a.add(i)
            used_b.add(j)
    return min(1.,total),len(used_a)

def pol(mode,adduct):
    s=str(mode).strip().lower()
    if s in {'positive','pos','+','1'}:return '+'
    if s in {'negative','neg','-','-1'}:return '-'
    return str(adduct)[-1:] if str(adduct).endswith(('+','-')) else None

def vector(value):
    if isinstance(value,str):
        return [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?',value)]
    return list(value)

def peakset(mz,intensity,packed=None):
    try:
        if packed is None:
            pairs=zip(vector(mz),vector(intensity),strict=True)
        else:
            if isinstance(packed,str):
                try: packed=json.loads(packed)
                except ValueError:
                    vals=vector(packed)
                    pairs=zip(vals[::2],vals[1::2],strict=True)
                    packed=None
            if packed is not None:
                if isinstance(packed,dict):
                    pairs=zip(vector(packed.get('mz',packed.get('mzs'))),vector(packed.get('intensity',packed.get('intensities'))),strict=True)
                else:
                    pairs=((x.get('mz',x.get('m/z')),x.get('intensity')) if isinstance(x,dict) else x for x in packed)
        clean=sorted((float(m),float(y)) for m,y in pairs if math.isfinite(float(m)) and math.isfinite(float(y)) and m>0 and y>0)
        if len(clean)<3:return None
        masses,ints=zip(*clean)
        total=sum(ints)
        return masses,tuple(math.sqrt(y/total) for y in ints)
    except (ValueError,TypeError,OverflowError):
        return None

def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) and v>0 else None
    except (ValueError,TypeError,OverflowError):
        return None

def enabled(sim, lib):
    return sim is not None and lib is not None and math.isfinite(sim) and math.isfinite(lib) and sim < .80 and lib < .825

def promote(base, ranked, sim, lib, identity):
    if not enabled(sim, lib) or not ranked:
        return base, False
    score, peaks, key, smiles = ranked[0]
    margin = score - (ranked[1][0] if len(ranked)>1 else 0.)
    if score < .85 or peaks < 5 or margin < .05:
        return base, False
    return ([smiles]+[s for s in base if identity(s)!=key])[:25], True

def q9_fixture():
    base = list(map(str,range(25)))
    rank = [(.9,50,'3','3'),(.7,10,'5','5')]
    identity = str
    assert promote(base, rank,.5,.2,identity)==(['3','0','1','2']+base[4:],True)
    assert promote(base,[(.9,50,'25','25')],.5,.2,identity)==(['25']+base[:24],True)
    assert promote(base,[rank[0],(.87,10,'5','5')],.5,.2,identity)==(base,False)
    assert promote(base,[(.9,4,'3','3')],.5,.2,identity)==(base,False)
    assert promote(base,rank,.8,.2,identity)==(base,False)
    assert promote(base,rank,.5,.825,identity)==(base,False)
    assert cosine(([1,2,3],[.5,.5,.5]),([1,2,3],[.5,.5,.5]))==(.75,3)

def gnps_run():
    t0=time.monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    assert rdBase.rdkitVersion=='2026.03.3'
    root=Path('/kaggle/input')
    work=Path('/kaggle/working')
    comp=Path(str(globals().get('COMP','')))
    if not (comp/'test.parquet').is_file() or not (comp/'sample_submission.csv').is_file():
        comp,=[p.parent for p in root.rglob('sample_submission.csv') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower() and (p.parent/'test.parquet').is_file()]
    submission=work/'submission.csv'
    def read(path):
        with path.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            assert reader.fieldnames==['molecule_id','smiles']
            return list(reader)
    original=submission.read_bytes()
    q8_rows=read(submission)
    ids=[r['molecule_id'] for r in q8_rows]
    assert len(ids)==len(set(ids)) and ids==[r['molecule_id'] for r in read(comp/'sample_submission.csv')]
    ev=work/'frozen_candidate_evidence.parquet'
    if not ev.is_file():ev=work/'pre_vt_state'/'frozen_candidate_evidence.parquet'
    lib={}
    live_sim={}
    for row in pq.read_table(ev,columns=['molecule_id','library_max','processed']).to_pylist():
        q=str(row['molecule_id'])
        value=row['library_max']
        if value is None or not math.isfinite(value):continue
        lib[q]=max(lib.get(q,-math.inf),value)
        if row['processed']:live_sim[q]=max(live_sim.get(q,-math.inf),value)
    sim_file=work/'direct_lib_sim.json'
    sim=json.loads(sim_file.read_text()) if sim_file.is_file() else live_sim
    extra_lib=globals().get('LIB_MAX')
    if isinstance(extra_lib,dict):
        for k,v in extra_lib.items():lib[str(k)]=max(lib.get(str(k),0.),float(v))
    selected={q for q in ids if q in live_sim and enabled(sim.get(q),lib.get(q))}
    test=pq.read_table(comp/'test.parquet',columns=['molecule_id','ionization_mode','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']).to_pylist()
    def observations(rows):
        out=defaultdict(list)
        for r in rows:
            mass=number(r['precursor_mz'])
            sign=pol(r['ionization_mode'],r['adduct'])
            peaks=peakset(r['ms2_mzs'],r['ms2_normalized_intensities'])
            if mass and sign and peaks:out[str(r['molecule_id'])].append((mass,sign,peaks))
        return out
    gnps,=[p for p in root.rglob('gnps_cc0_trainschema.parquet') if 'casmi26-gnps-community-cc0' in p.parts]
    file=pq.ParquetFile(gnps)
    columns=['precursor_mz','ionization_mode','library','instrument_type','spectrum_id']
    payload=['normalized_smiles','ms2_mzs','ms2_normalized_intensities']
    names=set(file.schema_arrow.names)
    assert set(columns+payload+['inchikey14'])<=names
    if 'license' in names:columns.append('license')
    meta=[]
    excluded=0
    for group in range(file.num_row_groups):
        part=[]
        for i,r in enumerate(file.read_row_group(group,columns=columns).to_pylist()):
            if re.search('enveda|casmi26',' '.join(str(r[k]) for k in ('library','instrument_type','spectrum_id')),re.I):
                excluded+=1
                continue
            if 'license' in r and re.sub('[^a-z0-9]','',str(r['license']).lower()) not in {'cc0','cc010'}:continue
            mass=number(r['precursor_mz'])
            sign=pol(r['ionization_mode'],None)
            if mass and sign:part.append((i,mass,sign,r))
        meta.append(part)
    assert file.metadata.num_rows==506939 and excluded==0
    taut=rdMolStandardize.TautomerEnumerator()
    @lru_cache(None)
    def identity(s):
        mol=Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None) if mol is not None else None
    def match(query):
        targets={s:np.sort([m for rows in query.values() for m,sign,_ in rows if sign==s]) for s in '+-'}
        indexed={'+':[],'-':[]}
        for group,part in enumerate(meta):
            selected_rows=[]
            for sign in '+-':
                t=targets[sign]
                if not len(t):continue
                subset=[row for row in part if row[2]==sign]
                m=np.array([row[1] for row in subset])
                if not len(m):continue
                j=np.searchsorted(t,m/(1+1e-5))
                take=(j<len(t)) & (t[np.minimum(j,len(t)-1)]<=m/(1-1e-5))
                selected_rows.extend(row for row,keep in zip(subset,take,strict=True) if keep)
            if not selected_rows:continue
            # Parquet reads physical row groups. Take only selected rows before Python peak decoding.
            table=file.read_row_group(group,columns=payload).take(pa.array([r[0] for r in selected_rows],type=pa.int64()))
            for (_,mass,sign,r),row in zip(selected_rows,table.to_pylist(),strict=True):
                smiles=row['normalized_smiles']
                if not isinstance(smiles,str):continue
                peaks=peakset(row['ms2_mzs'],row['ms2_normalized_intensities'])
                if not peaks:continue
                key=identity(smiles)
                if key:indexed[sign].append((mass,key,peaks,r['instrument_type'] or '',r['library'] or '',r['spectrum_id'] or '',smiles))
        for sign in indexed:indexed[sign].sort(key=lambda x:x[0])
        masses={s:np.array([x[0] for x in v]) for s,v in indexed.items()}
        result={}
        for q,spectra in query.items():
            hits={}
            for m,sign,peaks in spectra:
                lo=np.searchsorted(masses[sign],m*(1-1e-5),side='left')
                hi=np.searchsorted(masses[sign],m*(1+1e-5),side='right')
                for _,key,p,instrument,library,sid,smiles in indexed[sign][lo:hi]:
                    cos,n=cosine(peaks,p)
                    if n<3:continue
                    hit=(cos,n,key,instrument,library,sid,smiles)
                    if key not in hits or hit>hits[key]:hits[key]=hit
            result[q]=[(cos,n,key,smiles) for cos,n,key,_,_,_,smiles in sorted(hits.values(),reverse=True)]
        return result,sum(map(len,indexed.values()))
    assert len(test)>=5
    start=time.monotonic()
    # Each preview spectrum is a separate dry-run query, even if molecule IDs repeat.
    dry,indexed=match(observations([{**r,'molecule_id':str(i)} for i,r in enumerate(test[:5])]))
    elapsed=time.monotonic()-start
    assert indexed>0 and math.isfinite(elapsed) and submission.read_bytes()==original
    print(f'SUB_Q9_GNPS_DRYRUN|gnps_rows={file.metadata.num_rows}|enveda_excluded={excluded}|dryrun_mols=5|dryrun_hits={sum(bool(v) for v in dry.values())}|dt_dryrun_s={elapsed:.3f}',flush=True)
    ranks,_=match(observations([r for r in test if str(r['molecule_id']) in selected]))
    result=[]
    triggered=changed=0
    for row in q8_rows:
        q=row['molecule_id']
        old=row['smiles']
        sep=';' if ';' in old else ' '
        base=[s.strip() for s in old.split(sep) if s.strip()]
        base_keys=[identity(s) for s in base]
        assert 1<=len(base)<=25 and all(base_keys),q
        new,fired=promote(base,ranks.get(q,[]),sim.get(q),lib.get(q),identity) if q in selected else (base,False)
        keys=[identity(s) for s in new]
        assert 1<=len(new)<=25 and all(keys),q
        assert all(keys.count(k)<=max(1,base_keys.count(k)) for k in set(keys)),q
        value=sep.join(new) if new!=base else old
        if q not in selected or not fired:assert value==old
        triggered+=fired
        changed+=value!=old
        result.append({**row,'smiles':value})
    temp=submission.with_suffix('.gnps.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['molecule_id','smiles'])
        writer.writeheader()
        writer.writerows(result)
    written=read(temp)
    assert written==result and [r['molecule_id'] for r in written]==ids
    assert all(a==b for a,b in zip(q8_rows,written,strict=True) if a['molecule_id'] not in selected)
    os.replace(temp,submission)
    print(f'SUB_Q9_GNPS_RECEIPT|total_mols={len(ids)}|eligible_lt80={len(selected)}|gnps_r1_triggered={triggered}|gnps_r1_changed={changed}|ge80_byte_exact=True|rdkit_ver={rdBase.rdkitVersion}|dt_gnps_s={time.monotonic()-t0:.3f}|peak_vram_mib={max(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count()))/2**20:.0f}',flush=True)

q9_fixture()
gnps_run()
