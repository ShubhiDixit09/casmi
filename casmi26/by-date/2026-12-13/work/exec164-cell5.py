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
assert digest(fold)=='ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0',digest(fold)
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

from statistics import median

def request_id(key):
    panel,q,blind=key
    return f'{panel}:{q}/{int(blind)}'

def scan(rid,r):
    return dict(molecule_id=rid,adduct=r.adduct,precursor_mz=r.precursor_mz,ms2_mzs=r.ms2_mzs,
                ms2_normalized_intensities=r.ms2_normalized_intensities,collision_energy_ev=r.collision_energy_ev,
                ionization_mode='negative' if r.adduct.endswith('-') else 'positive')

def capture(requests):
    frame=[]; rankings={}
    for key,candidates in requests.items():
        rid=request_id(key)
        ranked=list(candidates)
        # A singleton novel slate needs one existing candidate to pass Q6's two-valid-graph guard.
        if len(ranked)==1:
            ranked.extend(s for s in STATE[key][0] if s not in ranked)
            ranked=ranked[:2]
        assert len(ranked)>=2 and len(set(ranked))==len(ranked),rid
        rankings[rid]=ranked
        frame.extend(scan(rid,row) for row in observations[key])
    spectrum_table=pd.DataFrame(frame)
    actual=set(spectrum_table.molecule_id)
    assert actual==set(rankings),(list(rankings)[:5],list(actual)[:5])
    received=capture_neural(spectrum_table,rankings)
    coverage={c:sum(any(v is not None and isfinite(v) for v in vals.values())
                    for vals in received[c].values()) for c in channels}
    print('GUARD_NEURAL_COVERAGE',coverage,flush=True)
    if not all(coverage.values()):
        raise RuntimeError(f'Empty neural channel {coverage}; request_keys={list(rankings)[:5]}; spectrum_ids={spectrum_table.molecule_id.head().tolist()}')
    return received
assert _ig_torch.cuda.device_count()==2
channels=('v10','v9','v7_crossphys')
warm={}
for tag,q in sorted(eligible_rows):
    k=(tag,q,False)
    start,ref,data,*_=STATE[k]
    ss=[s for s in start if all(s in data[c] for c in channels)][:2]
    if len(ss)==2:warm[k]=ORIGINAL_K2[k]
    if len(warm)==10:break
assert len(warm)==10
t0=time.monotonic()
warm_scores=capture(warm)
errors={c:[] for c in channels}
print(f'GUARD_V2_OUTLIER_REPLAY|query={list(warm)[9]}|subset_candidate_index=1',flush=True)
for k,ss in warm.items():
    for c in channels:
        values=warm_scores[c].get(request_id(k),{})
        cached=STATE[k][2][c]
        for sm in ss:
            got=values.get(sm)
            if sm in cached and got is not None and isfinite(got):
                errors[c].append((abs(got-cached[sm]),k,sm))
for c,entries in errors.items():
    assert entries,(c,'no comparisons')
    d=[row[0] for row in entries]
    median_diff,p95=np.quantile(d,[.5,.95])
    worst=sorted(entries,key=lambda x:x[0],reverse=True)[:3]
    print(f'GUARD_WARMUP_FULLSLATE|channel={c}|n={len(d)}|median={median_diff:.8g}|p95={p95:.8g}|max={max(d):.8g}|worst_key={worst[0][1:]}|worst3={worst}',flush=True)
    assert len(d)>=200 and median_diff<=1e-4 and max(d)<=1e-2,(c,len(d),median_diff,max(d))
    if max(d)>1e-3:print(f'WITHIN_FP16_SLATE_TOL|channel={c}',flush=True)

def scoring_slate(base, novel):
    return list(dict.fromkeys([*base,*novel]))

scoremaps={}; raw_rows=[]; fresh_rr={}
todo=[k for k,v in extra.items() if v and k[:2] in eligible_rows]
for off in range(0,len(todo),32):
    batch=todo[off:off+32]
    with _ig_torch.cuda.device((off//32)%2):
        got=capture({k:scoring_slate(ORIGINAL_K2[k],extra[k]) for k in batch})
        real_keys=[k for k in batch if not k[2]]
        fresh=capture({k:ORIGINAL_K2[k] for k in real_keys}) if real_keys else {}
    for k in batch:
        rid=request_id(k)
        scoremaps[k]={c:got[c].get(rid,{}) for c in channels}
        assert all(scoremaps[k].values()),(rid,'missing fresh channels')
        for sm in scoring_slate(ORIGINAL_K2[k],extra[k]):
            raw_rows.append(dict(panel=k[0],q=k[1],blind=k[2],smiles=sm,novel=sm in extra[k],**{c:scoremaps[k][c].get(sm) for c in channels}))
    for k in real_keys:
        start,ref,data,sim,neg,truth,_=STATE[k]
        neural={c:fresh[c].get(request_id(k),{}) for c in channels}
        assert all(neural.values()),(k,'missing fresh K2 channels')
        fresh_data={**data,**neural}
        fresh_start=keep1(ORIGINAL_K2[k],fresh_data,LIB_GATE[k])
        fresh_rr[k]=rr(fuse(fresh_start,fresh_data,sim,neg),truth)
    tmp='/kaggle/working/play2b_guard_scores.tmp'
    pd.DataFrame(raw_rows).to_parquet(tmp,index=False)
    os.replace(tmp,'/kaggle/working/play2b_guard_scores.parquet')
    print(f'GUARD_PROGRESS|done={min(off+32,len(todo))}|total={len(todo)}',flush=True)
pd.DataFrame(raw_rows).to_csv('/kaggle/working/play2b_guard_scores.csv',index=False)
for name,g in groups.items():
    comparison=[(fresh_rr.get((r.panel,r.q,False),r.proxy),r.proxy) for r in g.itertuples()]
    fresh_mean=fmean(x for x,_ in comparison)
    cached_mean=fmean(y for _,y in comparison)
    print(f'GUARD_FRESH_K2_PARITY|cohort={name}|fresh_mrr={fresh_mean:.10f}|cached_mrr={cached_mean:.10f}|delta={fresh_mean-cached_mean:.10g}|rr_changed={sum(x!=y for x,y in comparison)}',flush=True)
    assert abs(fresh_mean-cached_mean)<1e-4,(name,fresh_mean,cached_mean)
if not raw_rows:
    pd.DataFrame(columns=['panel','q','blind','smiles',*channels]).to_parquet('/kaggle/working/play2b_guard_scores.parquet',index=False)

names=['RESERVE_R21_ONLY','RESERVE_PRE_Q6_K3_LOCK1','RESERVE_PRE_Q6_K5_LOCK1','RESERVE_PRE_Q6_K5_LOCK2']
def orders(k):
    start,ref,data,sim,neg,truth,active=STATE[k]
    v=extra.get(k,[]) if active and eligible(sim) else []
    if not v:return dict.fromkeys(names,ref)
    result={names[0]:[*ref[:20],*v[:3],*ref[20:]][:25]}
    combined={**data,**scoremaps[k]}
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
