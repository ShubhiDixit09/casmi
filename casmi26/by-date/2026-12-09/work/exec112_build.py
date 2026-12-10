import ast,json
from pathlib import Path
src=Path('casmi26_gold/m76_q2_clean_ablation_gpu')
d=Path('casmi26_gold/m76_q2_cpu_dissect')
replay=(src/'replay.py').read_text(encoding='utf-8-sig')
sc=(src/'scorecard.py').read_text(encoding='utf-8-sig').split("if 'RAW' in globals():")[0]
sc=sc[:sc.index('    def build(')]
sc+= """
    sparse_native=pool_physics(physical,'native',.25)
    entropy_only=dict(native)
    entropy_only.update({k:v for k,v in pool_physics(physical,'entropy').items() if k[2]=='fiora'})
    ids=sorted(baseline)
    draws=np.random.default_rng(109).integers(len(ids),size=(1000,len(ids)))
    neg=np.array([regime[q]=='Regime_C_neg' for q in ids])
    pos=np.array([regime[q]=='Regime_C_uncov_pos' for q in ids])
    low=np.array([direct.get(q,1.)<.80 for q in ids])
    def simulate(view='all',physics=native,adjust=False,swap=None,shield=.8,as_base=False):
        results={}
        for blind in (False,True):
            results[blind]={}
            for q in sorted(blind_ids if blind else baseline):
                original=baseline[q]
                data=channels_for(q,blind,view,physics)
                order=original if as_base else keep(q,original,data,view=='positive')
                if adjust and direct.get(q,1.)<.80:
                    order=fiora_delta(order,channels_for(q,blind,view,native)['fiora'],data['fiora'])
                if swap is not None and direct.get(q,1.)<shield:
                    old=order
                    order=unanimous_swap(order,data,direct.get(q),swap,identify,get_formula,allow_physics=True)
                    if not blind and old[0]!=order[0]:
                        active=[k for k in (*NEURAL,'iceberg','glacier') if data[k]]
                        margin=min(z[order[0]]-z[old[0]] for z in (standardize(old,data[k]) for k in active))
                        rr0=reciprocal(old,truth[q],identify);rr1=reciprocal(order,truth[q],identify)
                        polarity,n_spec,n_peaks=meta[q]
                        outcome='RESCUE' if rr1>rr0 else ('DAMAGE' if rr1<rr0 else 'NEUTRAL')
                        print(f'M76_FLIP|tau={swap:.2f}|shield={shield:.2f}|id={q}|outcome={outcome}|polarity={polarity}|sim={direct[q]:.6f}|active={len(active)}|icegl={len(active)-4}|margin={margin:.6f}|old_rr={rr0:.6f}|new_rr={rr1:.6f}|n_spectra={n_spec}|n_peaks_max={n_peaks}',flush=True)
                results[blind][q]=order
        return results
    def vector(result):
        return np.array([reciprocal(result[False][q],truth[q],identify) for q in ids])
    arms={'M1':simulate(as_base=True),'Q1':simulate(view='positive'),'KEEP1':simulate()}
    references={k:vector(v) for k,v in arms.items()}
    parity=max(abs(references[k].mean()-v) for k,v in [('M1',.679392),('Q1',.679824),('KEEP1',.681553)])
    print(f'PARITY_MAX_DIFF={parity:.9g}',flush=True)
    if parity>=1e-6:raise RuntimeError('Baseline parity failed')
    arms.update(FIORA_entropy_only=simulate(physics=entropy_only,adjust=True),
                sparse_lt5_only=simulate(physics=sparse_native,adjust=True),
                both=simulate(physics=sparse,adjust=True))
    references['ENT']=vector(arms['FIORA_entropy_only'])
    for tau,shield in ((.15,.8),(.30,.8),(.50,.8),(.30,.70)):
        arms[f'ent_swap_{tau:.2f}_shield{shield:.2f}']=simulate(physics=entropy_only,adjust=True,swap=tau,shield=shield)
    for k,arm in arms.items():
        v=vector(arm)
        fields=[]
        for label in ('M1','Q1','ENT','KEEP1'):
            delta=v-references[label]
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            fields.append(f'd_{label}={delta.mean():.6f}|ci_{label}={lo:.6f},{hi:.6f}')
        d=v-references['Q1']
        blind_delta=np.mean([reciprocal(arm[False][q],truth[q],identify)-reciprocal(arm[True][q],truth[q],identify) for q in blind_ids])
        anchor=arms['FIORA_entropy_only' if k.startswith('ent_swap') else 'M1'][False]
        flips=sum(identify(arm[False][q][0])!=identify(anchor[q][0]) for q in ids)
        print(f'M76_EXACT|arm={k}|MRR25={v.mean():.6f}|'+ '|'.join(fields)+f'|C_pos={v[pos].mean():.6f}|C_neg={v[neg].mean():.6f}|live_lt80={v[low].mean():.6f}|rescues_Q1={(d>0).sum()}|damages_Q1={(d<0).sum()}|flips={flips}|blind_delta={blind_delta:.6f}',flush=True)
"""
driver=(d/'exact_driver.py').read_text(encoding='utf-8-sig')
n=json.loads((d/'notebook.ipynb').read_text())
s=replay+'\n'+sc+'\n'+driver
compile(ast.parse(s),'cpu-v2','exec');n['cells'][0]['source']=s.splitlines(keepends=True)
(d/'notebook.ipynb').write_text(json.dumps(n,indent=1))
p=d/'kernel-metadata.json';m=json.loads(p.read_text());m['kernel_sources']=[k for k in m['kernel_sources'] if 'analog' not in k];m['dataset_sources']=['metric/rdkit-2026-3-3-wheel','dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'];p.write_text(json.dumps(m,indent=2))
print('CPU_V2_AST_PASS')
