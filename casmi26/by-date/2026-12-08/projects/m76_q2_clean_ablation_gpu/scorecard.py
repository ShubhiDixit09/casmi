from collections import Counter

def score_arms(baseline, truth, direct, library, regime, blind_ids, records, identify, get_formula, rerank):
    raw_neural=defaultdict(dict)
    physical=[]
    for row in records:
        if row['view']=='spectrum':
            physical.append(row)
        elif row['native'] is not None:
            raw_neural[row['query_id'],row['blind'],row['view'],row['channel']][row['smiles']]=row['native']

    def channels_for(q,blind,view,physics):
        data={k:raw_neural[q,blind,view,k] for k in NEURAL}
        for k in PHYSICS:
            data[k]={s:physics[q,blind,k,s] for s in baseline[q] if (q,blind,k,s) in physics}
        return data

    native=pool_physics(physical,'native')
    sparse=pool_physics(physical,'entropy',.25)
    drop=pool_physics(physical,'entropy',0.)
    cos=pool_physics(physical,'cosine')
    for channel in PHYSICS[:2]:
        keys=[k for k in native if k[2]==channel and k in cos]
        if keys:
            print(f'Q2_NATIVE_SANITY|channel={channel}|n={len(keys)}|mean_abs_delta={fmean(abs(native[k]-cos[k]) for k in keys):.6f}',flush=True)

    def keep(q,order,data,exact):
        if len(order)<3 or library.get(q,0.)>=.825:return order
        if not all(data[k] for k in NEURAL):return order
        has_ice,has_gl=bool(data['iceberg']),bool(data['glacier'])
        if exact and not (has_ice and has_gl):return order
        if has_ice and has_gl:
            names=('iceberg','glacier',*NEURAL);weights=(.25,.25,.22,.10,.10,.08)
        elif has_ice or has_gl:
            names=('iceberg' if has_ice else 'glacier',*NEURAL);weights=(.34,.26,.14,.14,.12)
        else:
            names=NEURAL;weights=(.48,.22,.16,.14)
        tail=order[1:]
        ix=rerank(tail,None,[1/(j+2) for j in range(len(tail))],
                  [get_formula(s) or '' for s in tail],[data[x] for x in names],list(weights),
                  top_n=len(tail),min_covered=2)
        result=[order[0],*[tail[i] for i in ix]]
        if sorted(result)!=sorted(order):raise ValueError(f'Invalid KEEP1 permutation: {q}')
        return result

    def fiora_delta(order,base_scores,experiment):
        # Incremental evidence change on frozen M1. Keep rank 1 fixed.
        if len(order)<3:return order
        a=standardize(order,base_scores);b=standardize(order,experiment)
        covered=set(a)&set(b)
        if len(covered)<2:return order
        indices=[i for i in range(1,len(order)) if order[i] in covered]
        ranked=sorted(indices,key=lambda i:(-(1/(i+1)+.40*(b[order[i]]-a[order[i]])),i))
        result=list(order)
        for dst,src in zip(indices,ranked):result[dst]=order[src]
        return result

    def build(name,view='all',physics=native,swap=None,entropy=False,base_only=False):
        result={}
        for blind in (False,True):
            pred={}
            for q in (sorted(blind_ids) if blind else sorted(baseline)):
                order=baseline[q]
                data=channels_for(q,blind,view,physics)
                if not base_only:
                    order=keep(q,order,data,view=='positive')
                    if entropy and direct.get(q,1.)<.80:
                        old=channels_for(q,blind,view,native)['fiora']
                        order=fiora_delta(order,old,data['fiora'])
                    if swap:
                        threshold,allow_physics=swap
                        order=unanimous_swap(order,data,direct.get(q),threshold,identify,get_formula,allow_physics=allow_physics)
                pred[q]=order
            result[blind]=pred
        emit_score(name,baseline,result[False],result[True],truth,direct,regime,identify)
        return fmean(reciprocal(result[False][q],truth[q],identify) for q in truth)

    build('ARM_0_M1',base_only=True)
    build('ARM_1_Q1_EXACT',view='positive')
    plain=build('ARM_2_ALLPOL_KEEP1')
    options=[]
    for name,allow,grid in [('ARM_3_SWAP_NO_ICEGL',False,(0.,.15,.30,.50,.75)),
                             ('ARM_4_SWAP_ALL_ACTIVE',True,(.15,.30,.50,.75))]:
        for margin in grid:
            value=build(f'{name}_tau{margin:.2f}',swap=(margin,allow))
            options.append((value,margin,allow))
    build('ARM_5_SPARSE_AND_FIORA_ENTROPY',physics=sparse,entropy=True)
    build('ARM_5_DROP_SPARSE_AND_FIORA_ENTROPY',physics=drop,entropy=True)
    best,margin,allow=max(options)
    print(f'Q2_COMBINED_SELECTION|tau={margin:.2f}|all_active={allow}|chosen_on_same_panel=True|swap_delta={best-plain:.6f}',flush=True)
    build('ARM_6_COMBINED_EXPLORATORY',physics=sparse,swap=(margin,allow),entropy=True)

if 'RAW' in globals():
    from gl_fuse import rerank_multi
    score_arms(BASE,TRUTH,DIRECT,LIBMAX,REGIME,BLIND_IDS,RAW,identity,formula,rerank_multi)
    signal.alarm(0)
