from pathlib import Path
import json
p=Path('casmi26_gold/exec60_analog/notebook.ipynb')
n=json.loads(p.read_text());s=n['cells'][1]['source']
s=s.replace('lib.add[r]','lib.adduct[r]')
s=s.replace('    parts = []\n    for fold','    print(f"M54_ANALOG15|TRAIN_SPECS_PASS|n={len(train_specs(0))}",flush=True)\n    parts = []\n    for fold')
s=s.replace("('NP_VT15',set(NP_KEYS)&keys)]","('NP_VT15',set(NP_KEYS)&keys),('NON_NP_100',keys-set(NP_KEYS))]").replace('!= [338,238]','!= [338,238,100]')
s=s.replace('    exported = []','    exported = []\n    rank2_inputs = {}')
s=s.replace('        result = {}','        rank2_inputs[k]=(truth,direct,pred,bdirect,bpred,bool(blind),frame)\n        result = {}')
s=s.replace('for view,(cohort,ids) in enumerate(needed):','for cohort,ids in needed:\n        view=int(cohort=="NP_VT15")')
anchor='    # Refit on leave-one-molecule-out features'
rank2='''
    def select_rank2(blind_mode):
        chosen=[]
        for q,(_,di,pr,bdi,bpr,has,g) in rank2_inputs.items():
            if blind_mode and not has:continue
            di,pr=(bdi,bpr) if blind_mode else (di,pr)
            if di<.80 and pr:
                key,value=max(pr.items(),key=lambda row:row[1])
                if value>=-.5:
                    chosen.append((float(value),q,key))
        chosen.sort(reverse=True)
        return {q:k for _,q,k in chosen[:round(.5*len(chosen))]}
    selected=[select_rank2(False),select_rank2(True)]
    def replay_rank2(q,view,blind_mode):
        if q not in rank2_inputs:return np.nan if blind_mode else 0.
        truth,_,_,_,_,has,g=rank2_inputs[q]
        if blind_mode and not has:return np.nan
        if view:
            vt=g[g.in_vt]
            head=g[g.in_main & ~g.in_vt].sort_values('base_rank').head(1)
            g=pd.concat([vt,head])
        g=g.sort_values('blind_base_neural' if blind_mode else 'base_rank',ascending=not blind_mode,kind='stable')
        old=list(dict.fromkeys(g.smiles.map(lambda sm:identity(sm)[0])))[:25]
        k=selected[int(blind_mode)].get(q)
        if old and k is not None and k not in old[:2]:
            old=(old[:1]+[k]+[j for j in old[1:] if j!=k])[:25]
        return 1/(old.index(truth)+1) if truth in old else 0.
    for cohort,ids in needed:
        view=int(cohort=='NP_VT15')
        ids=sorted(ids)
        base=np.array([evaluations[q][view][0] for q in ids])
        real=np.array([replay_rank2(q,view,False) for q in ids])
        blind=np.array([replay_rank2(q,view,True) for q in ids])
        delta=real-base
        lo,hi=np.quantile(delta[rng.integers(len(ids),size=(1000,len(ids)))].mean(1),[.025,.975])
        print(f'M54_ANALOG15|cohort={cohort}|arm=guarded_rank2|n={len(ids)}|base_mrr25={base.mean():.6f}|insert_mrr25={real.mean():.6f}|recall25_base={(base>0).mean():.6f}|recall25_insert={(real>0).mean():.6f}|blind_n={np.isfinite(blind).sum()}|blind_mrr25={np.nanmean(blind):.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}',flush=True)

'''
s=s.replace(anchor,rank2+anchor)
if 'lib.add[' in s or 'TRAIN_SPECS_PASS' not in s:raise ValueError('Patch incomplete')
compile(s,'<analog>', 'exec')
n['cells'][1]['source']=s
p.write_text(json.dumps(n))
print('ANALOG_SYNTAX_PASS')
