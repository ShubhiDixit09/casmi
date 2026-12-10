def parent_features(query, pid_list, adduct, mapping, library):
    consensus=ps_consensus([(r['prec'],r['mz'],r['it']) for r in query])
    if consensus is None:
        return np.nan,np.nan
    candidates=[]
    for pid in pid_list:
        ref=library.get((mapping.get(int(pid)),adduct))
        if ref is not None:
            cosine,count=ps_modcos(consensus,ref)
            candidates.append((cosine,count))
    if not candidates:
        return np.nan,np.nan
    score,count=max(candidates,key=lambda x:(x[1]>=4,x[0],x[1]))
    return (score if count>=4 else 0.),count