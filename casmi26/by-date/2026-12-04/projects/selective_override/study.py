import hashlib
from sklearn.linear_model import Ridge
from rdkit.Chem.Scaffolds import MurckoScaffold

def study():
    import json
    from pathlib import Path
    rows = []
    for mode in MODES:
        for i,(key,mass,ad,smiles,_) in enumerate(QUERIES):
            pool = LISTS[mode][i]
            sm = smiles or known_smiles.get(key)
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=sm) if sm else ''
            group = scaffold or 'acyclic'
            seal = int.from_bytes(hashlib.sha256(('selective-1/'+group).encode()).digest()[:4],'big') % 4 == 0
            fps = [fingerprint(STRUCT[c][0]) if c in STRUCT else None for c in pool]
            usable = i in VALID and all(fp is not None for fp in fps) and len(fps)>0
            scores = np.asarray(fps) @ ZZ[i] if usable else np.full(len(pool),np.nan)
            donors=[j for j in VALID if j!=i and QUERIES[j][2]==ad]
            donor=min(donors,key=lambda j:abs(QUERIES[j][1]-mass)) if usable and donors else None
            blind=np.asarray(fps) @ ZZ[donor] if donor is not None else np.full(len(pool),np.nan)
            perm,x=proposal(scores)
            def rr(indices):
                rank=truth_rank(i,[pool[j] for j in indices])
                return 1/rank if rank<=25 else 0.
            base=rr(range(len(pool)))
            rows.append(dict(key=key,group=group,seal=seal,scenario=mode,pool=pool,truth=KEYMAP[key],
                             scores=scores,blind=blind,base=base,delta=rr(perm)-base,x=x))
    fit=[r for r in rows if not r['seal'] and r['x'] is not None]
    if len(fit)<20:raise ValueError('Insufficient development proposals')
    learner=Ridge(alpha=20.).fit([r['x'] for r in fit],[r['delta'] for r in fit])
    model=dict(coef=learner.coef_.tolist(),intercept=float(learner.intercept_),threshold=.01)
    receipt=[]
    for r in rows:
        def evaluate(values):
            order=apply_override(values,model)
            idx=next((i for i,j in enumerate(order) if r['pool'][j] in {r['truth'],r['key']}),None)
            return 0. if idx is None else 1/(idx+1)
        receipt.append(dict(key=r['key'],group=r['group'],seal=r['seal'],scenario=r['scenario'],
                            base=r['base'],result=evaluate(r['scores']),blind=evaluate(r['blind'])))
    frame=pd.DataFrame(receipt)
    frame.to_parquet('/kaggle/working/paired_results.parquet',index=False)
    held=frame[frame.seal].copy()
    if set(held.group)&set(frame[~frame.seal].group):raise ValueError('Scaffold overlap')
    held['delta']=held.result-held.base
    for mode,g in held.groupby('scenario'):
        print(f'OVERRIDE|{mode}|n={len(g)}|base={g.base.mean():.6f}|challenger={g.result.mean():.6f}|blind={g.blind.mean():.6f}|recall25={g.base.gt(0).mean():.6f}',flush=True)
    clustered=held.groupby('group').delta.agg(['sum','size']).to_numpy()
    draws=np.random.default_rng(1729).integers(len(clustered),size=(2000,len(clustered)))
    boot=clustered[draws].sum(axis=1)
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    passed=bool(lo>0 and held.result.mean()>held.blind.mean() and held.groupby('scenario').delta.mean().min()>=0)
    model.update(panel_gate=passed,production_validated=False)
    Path('/kaggle/working/override_model.json').write_text(json.dumps(model))
    print(f'OVERRIDE|SUMMARY|n_molecules={held.key.nunique()}|n_scaffolds={len(clustered)}|delta={held.delta.mean():.6f}|lo={lo:.6f}|hi={hi:.6f}|panel_pass={passed}',flush=True)
