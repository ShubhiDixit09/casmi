import os
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

assert len(f)==512 and len(paired)==509
for col,mrr,rec in [('base',.778251,.96094),('consensus',.780319,.97266)]:
    assert abs(f[col].mean()-mrr)<1e-4 and abs(f[col].gt(0).mean()-rec)<1e-4,(col,f[col].mean(),f[col].gt(0).mean())
print('PLAY2B_OVERLAP_NOTE|fold0_oof=VERIFIED|jnliang_neural_train_overlap=UNVERIFIED',flush=True)
state={}
wanted=set()
for row in fresh.itertuples(index=False):
    ident=str(row.inchikey14)
    specs=queries.get(ident,[])
    if not specs:
        state[ident]=(row.key,[],[],[],[],[],{})
        continue
    ii=[s['index'] for s in specs]
    base,challenger=rank_query(specs,z[ii],mass,keys,packed,len(bits))
    dd=[]
    for spec in specs:
        other=min((v for v in donors[spec['adduct']] if v[1]!=ident),key=lambda v:abs(v[0]-spec['mass']),default=None)
        if other is None:
            dd=[]
            break
        dd.append(other[2])
    _,bc=rank_query(specs,z[dd],mass,keys,packed,len(bits)) if dd else ([],[])
    novel=lambda x:[s for s in x if s not in set(base)][:5]
    ex,bex=novel(challenger),novel(bc)
    state[ident]=(row.key,base,ex,bex,ii,dd,dict((k,i) for i,k in enumerate(challenger)))
    wanted.update(base+ex+bex)
assert sum(bool(x[5]) for x in state.values())==509
mapping=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','smiles'],filters=[('key','in',sorted(wanted))])
smiles=dict(zip(mapping.key,mapping.smiles))
assert wanted<=smiles.keys() and all(isinstance(smiles[k],str) and smiles[k] for k in wanted)

@lru_cache(None)
def formula(key):
    mol=Chem.MolFromSmiles(smiles[key])
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None

def scan(rid,idx):
    r=source_scans[idx]
    return dict(molecule_id=rid,adduct=r.adduct,precursor_mz=r.precursor_mz,ms2_mzs=r.ms2_mzs,
                ms2_normalized_intensities=r.ms2_normalized_intensities,collision_energy_ev=r.collision_energy_ev,
                ionization_mode='negative' if r.adduct.endswith('-') else 'positive')

channels=('v10','v9','v7_crossphys')
preds={}
rows=[]
def checkpoint():
    path=Path('/kaggle/working/play2b_scores.parquet')
    tmp=path.with_suffix('.tmp')
    pd.DataFrame(rows).to_parquet(tmp,index=False)
    tmp.replace(path)

def run_batch(qids,gpu=0):
    frame=[]; requests={}; keymap={}
    for q in qids:
        truth,base,ex,bex,ii,dd,_=state[q]
        for blind,ids,extra in [(False,ii,ex),(True,dd,bex)]:
            rid=f'{q}/{int(blind)}'
            candidates=base+extra
            if not ids or not candidates:continue
            requests[rid]=[smiles[k] for k in candidates]
            assert len(set(requests[rid]))==len(candidates)
            keymap[rid]=candidates
            frame.extend(scan(rid,i) for i in ids)
    if not requests:return
    with _ig_torch.cuda.device(gpu):
        received=capture_neural(pd.DataFrame(frame),requests)
    for rid,ks in keymap.items():
        values=[{k:received[c].get(rid,{}).get(smiles[k]) for k in ks} for c in channels]
        preds[rid]=values
        for i,k in enumerate(ks):
            q,b=rid.rsplit('/',1)
            row=state[q]
            rows.append(dict(query=q,blind=bool(int(b)),candidate=k,smiles=smiles[k],truth=row[0],candidate_rank=i+1,
                             source='base' if k in row[1] else 'reserve',
                             **{c:v[k] for c,v in zip(channels,values)}))
    checkpoint()

assert _ig_torch.cuda.device_count()==2
start=time.monotonic()
# Score batches sequentially, alternating the assigned T4.
_ig_torch.cuda.reset_peak_memory_stats()
ids=list(state)
run_batch(ids[:10])
peak=_ig_torch.cuda.max_memory_reserved()/2**20
elapsed=time.monotonic()-start
print(f'PLAY2B_WARMUP|mols=10|elapsed_s={elapsed:.3f}|est_512_min={elapsed*512/600:.3f}|peak_vram_mib={peak:.0f}',flush=True)
assert all(any(r[c] is not None and isfinite(r[c]) for r in rows) for c in channels)
for offset in range(10,len(ids),25):
    run_batch(ids[offset:offset+25],gpu=((offset-10)//25)%2)
    print(f'PLAY2B_PROGRESS|done={min(offset+25,len(ids))}|elapsed_s={time.monotonic()-start:.1f}',flush=True)

def arms(q,blind):
    truth,base,ex,bex,ii,dd,fold_order=state[q]
    extra=bex if blind else ex
    if blind and not dd:return {}
    data=preds.get(f'{q}/{int(blind)}',[{}]*3)
    anchor=fuse_rank(base,data,formula)
    head=anchor[0] if anchor else None
    # Fold0 lock variant follows its consensus ranking across the baseline and novel sets.
    spec=queries.get(q,[])
    indices=dd if blind else ii
    if blind and indices:
        _,fold_ch=rank_query(spec,z[indices],mass,keys,packed,len(bits))
        fold_order={k:i for i,k in enumerate(fold_ch)}
    fold_rank=sorted(base+extra[:3],key=lambda k:fold_order.get(k,25+base.index(k) if k in base else 100))
    return {
        'BASE_Q6_TOP25':anchor[:25],
        'RESERVE_R21_ONLY':ordered_reserve(anchor,extra),
        'RESERVE_PRE_Q6_K3_LOCK1':fuse_rank(base+extra[:3],data,formula,extra[:3],head)[:25],
        'RESERVE_PRE_Q6_K3_FREE':fuse_rank(base+extra[:3],data,formula,extra[:3])[:25],
        'RESERVE_PRE_Q6_K5_LOCK1':fuse_rank(base+extra[:5],data,formula,extra[:5],head)[:25],
        'FOLD0_ONLY_BASE':base,
        'FOLD0_LOCK1_K3':locked(fold_rank,base[0] if base else None)[:25],
        'FOLD0_R21_K3':ordered_reserve(base,extra)}
real={q:arms(q,False) for q in ids}
blind={q:arms(q,True) for q in ids}
def rr(order,key):
    return 1/(order.index(key)+1) if key in order else 0.

scores=[];changes=[]
draws=np.random.default_rng(12012).integers(len(ids),size=(5000,len(ids)))
for arm in real[ids[0]]:
    ref='FOLD0_ONLY_BASE' if arm.startswith('FOLD0_') else 'BASE_Q6_TOP25'
    before=np.array([rr(real[q][ref],state[q][0]) for q in ids])
    after=np.array([rr(real[q][arm],state[q][0]) for q in ids])
    dif=after-before
    paired_ids=[i for i,q in enumerate(ids) if blind[q]]
    bd=np.array([rr(blind[ids[i]][arm],state[ids[i]][0])-rr(blind[ids[i]][ref],state[ids[i]][0]) for i in paired_ids])
    lo,hi=np.quantile(dif[draws].mean(1),[.025,.975])
    lost=int(((before==1)&(after!=1)).sum())
    if 'LOCK1' in arm:assert lost==0,arm
    rec=dict(arm=arm,reference=ref,n=len(ids),recall=(after>0).mean(),mrr=after.mean(),delta=dif.mean(),lo=lo,hi=hi,
          wins=int((dif>0).sum()),losses=int((dif<0).sum()),lost_first=lost,new_first=int(((before!=1)&(after==1)).sum()),
          recoveries=int(((before==0)&(after>0)).sum()),drop_best=(dif.sum()-max(0.,dif.max()))/(len(ids)-1),
          blind_n=len(bd),blind_delta=bd.mean(),real_minus_blind=(dif[paired_ids]-bd).mean())
    scores.append(rec)
    for i,q in enumerate(ids):
        if real[q][arm]!=real[q][ref]:changes.append(dict(arm=arm,q=q,truth=state[q][0],old_rr=before[i],new_rr=after[i]))
pd.DataFrame(scores).to_csv('/kaggle/working/play2b_scorecard.csv',index=False)
pd.DataFrame(changes,columns=['arm','q','truth','old_rr','new_rr']).to_csv('/kaggle/working/play2b_changed_rows.csv',index=False)
print(pd.DataFrame(scores).to_string(index=False),flush=True)
winner=[r['arm'] for r in scores if r['delta']>0 and r['drop_best']>0 and r['recoveries']>=3 and r['real_minus_blind']>0]
print('PROMOTE_PLAY2B_TO_NP234_GUARD='+','.join(winner) if winner else 'PLAY2B_DROP',flush=True)
signal.alarm(0)

