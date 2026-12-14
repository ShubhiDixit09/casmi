from statistics import fmean
import os
def lock_heads(order,base,n):
    head=base[:n]
    return head+[s for s in order if s not in head]

df['cohort']=np.where(df.panel=='NP234','NP234',np.where(df.key.isin(npkeys),'overlap','M76_disjoint'))
real=df[~df.blind]
groups={'NP234':real[real.panel=='NP234'],'M76_disjoint':real[real.cohort=='M76_disjoint'],
        'N75':real[real.cohort.eq('M76_disjoint')&real.natural_slice]}
for (name,g),n,old in zip(groups.items(),(234,101,75),(.925142,.664177,.808246)):
    assert len(g)==n and abs(g.proxy.mean()-old)<1e-6,(name,len(g),g.proxy.mean())
eligible_rows={(r.panel,r.q) for name in ('NP234','M76_disjoint') for r in groups[name].itertuples() if r.active}
assert sum(t=='NP234' for t,q in eligible_rows)==189 and sum(t=='M76' for t,q in eligible_rows)==62
inactive_missing={(r.panel,r.q) for r in groups['M76_disjoint'].itertuples() if not r.active and r.proxy==0}
sys.path.insert(0,str(one('fpnet.py','casmi26-v3-models').parent.parent))
from casmi import chem, fpnet
fold=one('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
assert digest(fold)=='__FOLD_SHA__',digest(fold)
pooldir=one('pool_meta.parquet','casmi26-v2-pool').parent
pool=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','mass'])
keys=pool.key.to_numpy()
mass=pool.mass.to_numpy()
packed=np.load(pooldir/'pool_fp.npy',mmap_mode='r')
bits=np.load(pooldir/'fp_bits.npy')
assert np.array_equal(bits,np.load(fold.with_name('fp_bits.npy')))
print('GUARD_PINS_PASS|raw=2|neural=5|fold0=1',flush=True)
bank=fpnet.ModelBank([str(fold)],device='cpu')
observations={}
for tag,slug,*_ in specs:
    obs=pd.read_parquet(one('ground_truth.parquet',slug).parent/'test.parquet')
    obs=obs.assign(molecule_id=obs.molecule_id.astype(str),q2_sid=np.arange(len(obs)))
    pairs=defaultdict(list)
    for row in obs.itertuples(index=False):
        if np.isfinite(row.precursor_mz):pairs[str(row.adduct),str(row.ionization_mode)].append(row)
    for q,g in obs.groupby('molecule_id',sort=True):
        if (tag,q) not in eligible_rows|inactive_missing:continue
        rs=list(g.itertuples(index=False));observations[tag,q,False]=rs
        if (tag,q,True) not in STATE:continue
        swapped=[]
        for row in rs:
            opts=[p for p in pairs[str(row.adduct),str(row.ionization_mode)] if p.molecule_id!=q and abs(p.precursor_mz-row.precursor_mz)<=2.]
            if not opts:break
            peer=min(opts,key=lambda p:(abs(p.precursor_mz-row.precursor_mz),int(p.q2_sid)))
            swapped.append(row._replace(ms2_mzs=peer.ms2_mzs,ms2_normalized_intensities=peer.ms2_normalized_intensities))
        assert len(swapped)==len(rs),(tag,q)
        observations[tag,q,True]=swapped

def choose(rows):
    usable=[]
    for r in rows:
        ad=r.adduct
        if ad not in chem.ADDUCTS or not np.isfinite(r.precursor_mz) or r.precursor_mz<=0:continue
        mz,it=fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        if len(mz)<3:continue
        ce=np.asarray(r.collision_energy_ev,float).reshape(-1);ce=ce[np.isfinite(ce)]
        neutral=float(chem.neutral_mass(np.array([r.precursor_mz]),np.array([ad]))[0])
        if not np.isfinite(neutral) or neutral<=0:continue
        item=dict(mz=mz,it=it,prec=r.precursor_mz,adduct_ix=chem.adduct_index(ad),
                  ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                  n_merged=1,mode=1. if ad.endswith('+') else -1.)
        usable.append((len(mz),ad,neutral,item))
    usable.sort(key=lambda x:-x[0])
    selected=[];seen=set()
    for _,ad,m,item in usable:
        sig=(ad,round(item['ce'],1),item['ce_known'])
        if sig in seen:continue
        selected.append((ad,m,item));seen.add(sig)
        if len(selected)==8:break
    return selected

all_items=[];plans={}
for k,rows in observations.items():
    selected=choose(rows)
    plans[k]=[dict(adduct=ad,mass=m,index=len(all_items)+i) for i,(ad,m,_) in enumerate(selected)]
    all_items.extend(item for _,_,item in selected)
z=np.concatenate([bank.logits_el(all_items[i:i+32])[0] for i in range(0,len(all_items),32)])
challengers={}
wanted=set()
for k,plan in plans.items():
    if not plan:continue
    index=[s['index'] for s in plan]
    _,rank=rank_query(plan,z[index],mass,keys,packed,len(bits))
    challengers[k]=rank; wanted.update(rank)
mapping=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','smiles'],filters=[('key','in',sorted(wanted))])
smiles=dict(zip(mapping.key,mapping.smiles))
assert wanted<=smiles.keys()
extra={}
for k,rank in challengers.items():
    seen={identity(s) for s in STATE[k][0]};candidates=[]
    for key in rank:
        sm=smiles[key];ik=identity(sm)
        if ik and ik not in seen:
            seen.add(ik);candidates.append(sm)
        if len(candidates)==5:break
    extra[k]=candidates

def reachable(g,active):
    miss=[r for r in g.itertuples() if r.proxy==0 and r.active==active]
    return sum(r.key in {identity(s) for s in extra.get((r.panel,r.q,False),[])} for r in miss),len(miss)
novel=lambda tag:sum(bool(extra.get((p,q,False))) for p,q in eligible_rows if p==tag)
print(f'GUARD_NOVELTY|np234_active_with_novel={novel("NP234")}/189|m76d_active_with_novel={novel("M76")}/62|m76d_missing_recovered={reachable(groups["M76_disjoint"],True)}|n75_missing_recovered={reachable(groups["N75"],True)}|inactive_diagnostic={reachable(groups["M76_disjoint"],False)}',flush=True)

def capture(requests):
    frame=[]
    for key,candidates in requests.items():
        for row in observations[key]:
            d=row._asdict();d['molecule_id']=':'.join(map(str,key));frame.append(d)
    return capture_neural(pd.DataFrame(frame),{':'.join(map(str,k)):v for k,v in requests.items()})
assert _ig_torch.cuda.device_count()==2
channels=('v10','v9','v7_crossphys')
warm={}
for tag,q in sorted(eligible_rows):
    k=(tag,q,False)
    start,ref,data,*_=STATE[k]
    s=next((s for s in start if all(s in data[c] for c in channels)),None)
    if s is not None:warm[k]=[s]
    if len(warm)==10:break
assert len(warm)==10
t0=time.monotonic()
warm_scores=capture(warm)
errors=[]
for k,ss in warm.items():
    for c in channels:
        got=warm_scores[c][':'.join(map(str,k))][ss[0]]
        errors.append(abs(got-STATE[k][2][c][ss[0]]))
assert len(errors)==30
print(f'GUARD_WARMUP|mols=10|comparisons=30|max_diff={max(errors):.8g}|elapsed_s={time.monotonic()-t0:.3f}',flush=True)
assert max(errors)<=1e-4,errors

scoremaps={}; raw_rows=[]
todo=[k for k,v in extra.items() if v and k[:2] in eligible_rows]
for off in range(0,len(todo),32):
    batch=todo[off:off+32]
    with _ig_torch.cuda.device((off//32)%2):
        got=capture({k:extra[k] for k in batch})
    for k in batch:
        rid=':'.join(map(str,k))
        scoremaps[k]={c:got[c].get(rid,{}) for c in channels}
        for s in extra[k]:raw_rows.append(dict(panel=k[0],q=k[1],blind=k[2],smiles=s,**{c:scoremaps[k][c].get(s) for c in channels}))
    tmp='/kaggle/working/play2b_guard_scores.tmp'
    pd.DataFrame(raw_rows).to_parquet(tmp,index=False)
    os.replace(tmp,'/kaggle/working/play2b_guard_scores.parquet')
    print(f'GUARD_PROGRESS|done={min(off+32,len(todo))}|total={len(todo)}',flush=True)
if not raw_rows:
    pd.DataFrame(columns=['panel','q','blind','smiles',*channels]).to_parquet('/kaggle/working/play2b_guard_scores.parquet',index=False)

names=['RESERVE_R21_ONLY','RESERVE_PRE_Q6_K3_LOCK1','RESERVE_PRE_Q6_K5_LOCK1','RESERVE_PRE_Q6_K5_LOCK2']
def orders(k):
    start,ref,data,sim,neg,truth,active=STATE[k]
    v=extra.get(k,[]) if active and eligible(sim) else []
    if not v:return dict.fromkeys(names,ref)
    result={names[0]:[*ref[:20],*v[:3],*ref[20:]][:25]}
    combined={c:{**data[c],**scoremaps[k].get(c,{})} for c in NET+PHYS}
    for name,count,lock in zip(names[1:],(3,5,5),(1,1,2)):
        ext=v[:count]
        r=fuse(start+ext,combined,sim,neg,swap=False,extra=ext)
        result[name]=lock_heads(r,ref,lock)[:25]
    return result
scores=[];changed=[]
for name,g in groups.items():
    ks=[(r.panel,r.q,False) for r in g.itertuples()]
    draws=np.random.default_rng(12012).integers(len(ks),size=(5000,len(ks)))
    paired=[i for i,(t,q,_) in enumerate(ks) if (t,q,True) in STATE]
    base=np.array([rr(STATE[k][1],STATE[k][5]) for k in ks])
    for arm in names:
        pred=[]
        for i,k in enumerate(ks):
            order=orders(k)[arm]
            _,ref,_,sim,_,truth,_=STATE[k]
            val=rr(order,truth);pred.append(val)
            if not eligible(sim):assert order==ref,(k,arm)
            if order!=ref:changed.append(dict(cohort=name,arm=arm,panel=k[0],q=k[1],sim=sim,old_rr=base[i],new_rr=val))
        pred=np.array(pred);delta=pred-base
        bd=[]
        for i in paired:
            k=(*ks[i][:2],True)
            bd.append(rr(orders(k)[arm],STATE[k][5])-rr(STATE[k][1],STATE[k][5]))
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        scores.append(dict(cohort=name,arm=arm,n=len(ks),recall=(pred>0).mean(),mrr=pred.mean(),delta=delta.mean(),lo=lo,hi=hi,
            wins=int((delta>0).sum()),losses=int((delta<0).sum()),lost_first=int(((base==1)&(pred!=1)).sum()),
            new_first=int(((base!=1)&(pred==1)).sum()),recoveries=int(((base==0)&(pred>0)).sum()),
            drop_best=(delta.sum()-max(0,delta.max()))/(len(ks)-1),blind_delta=np.mean(bd),
            real_minus_blind=(delta[paired]-bd).mean()))
pd.DataFrame(scores).to_csv('/kaggle/working/play2b_guard_scorecard.csv',index=False)
pd.DataFrame(changed,columns=['cohort','arm','panel','q','sim','old_rr','new_rr']).to_csv('/kaggle/working/play2b_guard_changed.csv',index=False)
print(pd.DataFrame(scores).to_string(index=False),flush=True)
by={(s['arm'],s['cohort']):s for s in scores}
winners=[]
for arm in names:
    n,m,p=(by[arm,c] for c in ('NP234','M76_disjoint','N75'))
    recovery=all(x['delta']>=0 for x in (m,p)) and m['recoveries']>=1
    clean=arm==names[0] and n['losses']==m['losses']==0
    if n['lost_first']==0 and n['delta']>=-.001 and (recovery or clean):winners.append(arm)
print('PROMOTE_PLAY2B_SUB_Q8='+','.join(winners) if winners else 'PLAY2B_GUARD_DROP',flush=True)
signal.alarm(0)
