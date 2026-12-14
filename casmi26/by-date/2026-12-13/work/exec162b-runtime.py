import os, subprocess, time
from concurrent.futures import ThreadPoolExecutor

assert len(FT1_UNCERTIFIED_M76_QS)==33
real=df[~df.blind]
dis=real[real.cohort=='M76_disjoint']
np234=real[real.panel=='NP234']
n75=dis[dis.natural_slice]
unseen=lambda frame:frame[~frame.q.isin(FT1_UNCERTIFIED_M76_QS)]
groups={'NP234':np234,'M76_disjoint':dis,'M76_disjoint_unseen68':unseen(dis),'N75':n75,'N75_unseen':unseen(n75)}
for frame,size,mrr in [(np234,234,.925142),(dis,101,.664177),(n75,75,.808246)]:
    assert len(frame)==size and abs(frame.proxy.mean()-mrr)<1e-6
assert len(groups['M76_disjoint_unseen68'])==68
print('FIORA_PROXY_PARITY_PASS',flush=True)
checkpoints={
 'OS':(one('fiora_OS_v1.0.0_state.pt','casmi26-fiora-os-v1'),'83221e187991f116a8aed1bf272dd656cf31721a177dcbb0239f414c8df31a0e'),
 'FT1':(one('fiora_timstof_best.pt','casmi26-fiora-timstof-ft'),'f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8')}
for label,(p,sha) in checkpoints.items():
    assert digest(p)==sha,(label,p)
    print(f'FIORA_PROBE_PINS_PASS|model={label}|sha256={sha}',flush=True)
manifest=one('manifest.json','casmi26-fiora-runtime-mount')
runtime_pin='9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566'
assert digest(manifest)==runtime_pin
runtime=manifest.parent
for name,value in json.loads(manifest.read_text())['files'].items():
    p=runtime/name
    assert p.stat().st_size==value['bytes'] and digest(p)==value['sha256'],name

def query_spec(row,peer):
    mz=np.asarray(peer.ms2_mzs,float);it=np.asarray(peer.ms2_normalized_intensities,float)
    if mz.shape!=it.shape:return None
    ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    if ok.sum()<3:return None
    ce=np.asarray(row.collision_energy_ev if row.collision_energy_ev is not None else [],float).reshape(-1)
    ce=ce[np.isfinite(ce)&(ce>1)&(ce<=100)]
    return dict(mz=mz[ok].tolist(),it=it[ok].tolist(),ce=[float(ce.mean())] if len(ce) else [20.,40.])

requests={};lookup={}
for tag,slug,*_ in specs:
    frame=pd.read_parquet(one('ground_truth.parquet',slug).parent/'test.parquet')
    frame=frame.assign(q2_sid=np.arange(len(frame)))
    proton=list(frame[frame.adduct=='[M+H]+'].itertuples(index=False))
    for row in proton:
        q=str(row.molecule_id);k=(tag,q,False)
        if k not in STATE or not STATE[k][-1]:continue
        if tag=='M76' and not dis.q.eq(q).any():continue
        rid=f'{tag}/{q}/0'
        if rid in requests:continue
        spec=query_spec(row,row)
        if spec is None:continue
        requests[rid]=dict(smiles=STATE[k][0],spec=spec);lookup[rid]=k
        blind=(tag,q,True)
        if blind in STATE:
            opts=[p for p in proton if str(p.molecule_id)!=q and str(p.ionization_mode)==str(row.ionization_mode) and abs(p.precursor_mz-row.precursor_mz)<=2.]
            if opts:
                peer=min(opts,key=lambda p:(abs(p.precursor_mz-row.precursor_mz),p.q2_sid))
                bspec=query_spec(row,peer)
                if bspec is not None:
                    bid=f'{tag}/{q}/1';requests[bid]=dict(smiles=STATE[blind][0],spec=bspec);lookup[bid]=blind
coverage={k for k in lookup.values() if not k[2]}
assert len(coverage)>=10
print('FIORA_POS_COVERAGE|'+'|'.join(f'{name}={sum((r.panel,r.q,False) in coverage for r in g.itertuples())}/{int(g.active.sum())}' for name,g in groups.items()),flush=True)
work=Path('/kaggle/working')
worker=work/'fiora_pos_worker.py';worker.write_text(WORKER)
warm=[rid for rid,k in lookup.items() if not k[2]][:10]

def run_model(model,gpu):
    ck,sha=checkpoints[model]
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'M50_DEVICE':'cuda:0','FIORA_RUNTIME_DIR':str(runtime),
         'FIORA_RUNTIME_MANIFEST_SHA':runtime_pin,'FIORA_FT_CHECKPOINT':str(ck),'FIORA_CHECKPOINT_SHA':sha}
    scores={}
    for label,ids in [('warmup',warm),('main',[k for k in requests if k not in warm])]:
        infile=work/f'{model}_{label}_input.json';outfile=work/f'{model}_{label}_output.json'
        infile.write_text(json.dumps({k:requests[k] for k in ids},allow_nan=False))
        start=time.monotonic()
        child=subprocess.run([sys.executable,str(worker),str(infile),str(outfile),str(time.time()+1740)],
                             capture_output=True,text=True,timeout=1800,env=env)
        if child.returncode:
            print(child.stdout[-4000:]+child.stderr[-4000:],flush=True)
            child.check_returncode()
        result=json.loads(outfile.read_text())['raw_scores']
        assert set(result)==set(ids),(model,label,len(result),len(ids))
        for rid,values in result.items():
            scores[lookup[rid]]={sm:float(v['cosine']) for sm,v in values.items() if v['cosine'] is not None}
        if label=='warmup':
            elapsed=time.monotonic()-start
            print(f'FIORA_POS_WARMUP|model={model}|mols=10|dt_s={elapsed:.3f}|est_400mol_min={elapsed*400/600:.3f}',flush=True)
    return scores

with ThreadPoolExecutor(max_workers=2) as executor:
    futures={m:executor.submit(run_model,m,i) for i,m in enumerate(checkpoints)}
    predicted={m:f.result() for m,f in futures.items()}
def certified(k):
    return k[0]=='NP234' or k[1] not in FT1_UNCERTIFIED_M76_QS
raw=[]
for model,values in predicted.items():
    for k,ranks in values.items():
        for sm,v in ranks.items():
            raw.append(dict(model=model,panel=k[0],q=k[1],blind=k[2],ft1_unseen=certified(k),smiles=sm,score=v))
assert raw
pd.DataFrame(raw).to_csv(work/'fiora_pos_probe_scores.csv',index=False)

def swap70(ref,data,pos,sim):
    if sim>=.70 or len(ref)<2 or not pos:return ref
    lead=ref[0];zs=[zmap({s:d.get(s) for s in ref}) for d in (data['v10'],data['v9'],data['v7_crossphys'],pos)]
    best=[]
    for i,c in enumerate(ref[1:],1):
        if not formula(lead) or formula(c)!=formula(lead) or identity(c)==identity(lead):continue
        if not all(c in z and lead in z for z in zs):continue
        d=[z[c]-z[lead] for z in zs]
        if min(d)>=.30:best.append((min(d),fmean(d),-i))
    if not best:return ref
    i=-max(best)[2]
    return [ref[i],*ref[:i],*ref[i+1:]]

arms={f'{m}_W{w:03}':(m,w/100) for m in checkpoints for w in (25,40,60)}
arms.update({f'{m}_POS_SWAP70':(m,None) for m in checkpoints})
def evaluate(k,arm):
    k2,start,ref,data,sim,neg,truth,active=STATE[k]
    model,weight=arms[arm]
    pos=predicted[model].get(k,{})
    if not active or not pos:return ref
    out=swap70(ref,data,pos,sim) if weight is None else fuse(start,data,sim,neg,pos=pos,weight=weight)
    assert eligible(sim) or out==ref
    return out

rows=[];solo=[]
for name,g in groups.items():
    keys2=[(r.panel,r.q,False) for r in g.itertuples()]
    base=np.array([rr(STATE[k][2],STATE[k][6]) for k in keys2],dtype=float)
    draws=np.random.default_rng(12012).integers(len(keys2),size=(5000,len(keys2)))
    for arm,(model,_) in arms.items():
        d=np.asarray([rr(evaluate(k,arm),STATE[k][6]) for k in keys2])-base
        bi=[i for i,k in enumerate(keys2) if k in predicted[model] and (*k[:2],True) in predicted[model]]
        bd=[rr(evaluate((*keys2[i][:2],True),arm),STATE[(*keys2[i][:2],True)][6])-rr(STATE[(*keys2[i][:2],True)][2],STATE[(*keys2[i][:2],True)][6]) for i in bi]
        lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
        rows.append(dict(cohort=name,arm=arm,n=len(d),MRR=float((base+d).mean()),delta=float(d.mean()),lo=lo,hi=hi,
                         wins=int((d>0).sum()),losses=int((d<0).sum()),paired=len(bi),blind_delta=np.mean(bd) if bd else np.nan,
                         real_minus_blind=(d[bi]-bd).mean() if bd else np.nan))
    for model in checkpoints:
        rr_rows=[];corr=[]
        for k in keys2:
            p=predicted[model].get(k,{})
            if not p:continue
            _,_,ref,data,_,_,truth,_=STATE[k]
            d={c:rr(sorted(data[c],key=data[c].get,reverse=True),truth) for c in ('iceberg','glacier','v10') if data[c]}
            d.update(pos=rr(sorted(p,key=p.get,reverse=True),truth),proxy=rr(ref,truth))
            rr_rows.append(d)
            corr.extend(dict(pos=score,iceberg=data['iceberg'].get(sm),glacier=data['glacier'].get(sm)) for sm,score in p.items())
        if not rr_rows:continue
        table=pd.DataFrame(rr_rows)
        rescue=int((table.pos.eq(1)&table.proxy.lt(1)).sum())
        orth=int((table.pos.eq(1)&table.proxy.lt(1)&table.get('iceberg',pd.Series(index=table.index,dtype=float)).lt(1)&table.get('glacier',pd.Series(index=table.index,dtype=float)).lt(1)).sum())
        record=dict(cohort=name,model=model,n=len(table),rank1_rescues=rescue,orthogonal_rank1_rescues=orth,**table.mean().to_dict())
        cm=pd.DataFrame(corr)
        for c in ('iceberg','glacier'):
            valid=cm[['pos',c]].dropna()
            for method in ('pearson','spearman'):
                record[f'{c}_{method}']=valid.corr(method=method).iloc[0,1] if len(valid)>1 else np.nan
        solo.append(record)
pd.DataFrame(rows).to_csv(work/'fiora_pos_probe_scorecard.csv',index=False)
pd.DataFrame(solo).to_csv(work/'fiora_pos_probe_solo.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
print(pd.DataFrame(solo).to_string(index=False),flush=True)
def valid(name,model):
    return model=='OS' or name in ('NP234','M76_disjoint_unseen68','N75_unseen')
go=any(valid(x['cohort'],arms[x['arm']][0]) and x['delta']>=.002 and x['real_minus_blind']>0 for x in rows)
go|=any(valid(x['cohort'],x['model']) and x['pos']>=.70 and x['orthogonal_rank1_rescues']>0 for x in solo)
print('PROMOTE_FT1_DIRECT_OR_TRAIN_V2' if go else 'FIORA_POS_REDUNDANT_PIVOT_EXTLIB',flush=True)

