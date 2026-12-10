import gc
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

from rdkit import Chem

WORK = Path('/kaggle/working')
START = time.monotonic()
TRAIN_END = START+3.8*3600
BATCH = 16


def emit(*fields):
    print('M21|'+'|'.join(map(str,fields)),flush=True)


def save_state(label,model):
    dest = WORK/f'fiora_timstof_{label}.pt'
    temp = dest.with_suffix('.tmp')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp)
    torch.load(temp,map_location='meta',weights_only=True)
    with temp.open('rb') as stream:
        sha = hashlib.file_digest(stream,'sha256').hexdigest()
    temp.replace(dest)
    emit('CHECKPOINT',label,f'sha256={sha}')
    return dest


def matrices(r):
    mz,it = np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
    mask = np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
    return mz[mask],it[mask],ce[np.isfinite(ce)&(ce>1)&(ce<=100)]


def compile_rows(rows,medians):
    out = []
    for r in rows:
        if time.monotonic()>=TRAIN_END:
            break
        try:
            if not isinstance(r.normalized_smiles,str):
                continue
            mz,it,ce = matrices(r)
            if len(mz)<3:
                continue
            mol = predictor.metabolite(r.normalized_smiles)
            mol.create_molecular_structure_graph()
            mol.compute_graph_attributes(predictor.node,predictor.bond)
            mol.add_metadata(dict(name=str(r.inchikey14),collision_energy=float(ce.mean()) if len(ce) else medians[r.adduct],
                                  instrument='HCD',precursor_mode=r.adduct),predictor.setup,predictor.rt)
            mol.fragment_MOL(depth=1)
            mol.match_fragments_to_peaks(mz.tolist(),it.tolist(),tolerance=15e-6)
            label = mol.compiled_probsALL
            if torch.isfinite(label).all() and label.sum()>0:
                out.append((r.adduct=='[M-H]-',mol.as_geometric_data(with_labels=True)))
        except (RuntimeError,ValueError,TypeError,KeyError,IndexError,ZeroDivisionError,AttributeError):
            continue
    return out


def loss_for(model,criterion,rows,amp):
    b = Batch.from_data_list([x[1] for x in rows]).to('cuda:0')
    assert next(model.parameters()).device==b.x.device
    with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        output = model(b)
    return criterion(output['fragment_probs'].float(),b.compiled_probsALL.float(),segment_ptr=output['segment_ptr'])


def val_loss(model,criterion,rows):
    model.eval()
    total = 0.
    with torch.no_grad():
        for i in range(0,len(rows),BATCH):
            x = rows[i:i+BATCH]
            total += loss_for(model,criterion,x,False).item()*len(x)
    model.train()
    return total/len(rows)


def train_full(parquet,avoid):
    split = json.loads(next(root.rglob('val_split_v2.json')).read_text())
    held = set().union(*(split[n] for n in ('np_examples','coconut','excluded_aliases')),avoid)
    st = pd.read_parquet(next(root.rglob('train_structs.parquet')),columns=['inchikey14','key'])
    resolved = set(st.loc[st.inchikey14.isin(held),'key'])
    held.update(st.loc[st.key.isin(resolved),'inchikey14'])
    rng = np.random.default_rng(21)
    choices = st.loc[~st.inchikey14.isin(held),'inchikey14'].drop_duplicates().to_numpy()
    selected = rng.choice(choices,min(14000,len(choices)),replace=False)
    val_keys = set(selected)
    strata = dict(zip(('[M+H]+','[M-H]-'),map(set,np.array_split(selected,2))))
    assert not val_keys&held
    cols = ['inchikey14','normalized_smiles','adduct','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    modes = ['[M+H]+','[M-H]-']
    frame = pd.read_parquet(parquet,columns=cols,filters=[('inchikey14','in',sorted(val_keys)),('adduct','in',modes)])
    medians = {}
    for a in modes:
        data = frame.loc[frame.adduct.eq(a),'collision_energy_ev']
        ce = np.concatenate([np.asarray(v if v is not None else [],float).reshape(-1) for v in data])
        ce = ce[np.isfinite(ce)&(ce>1)&(ce<=100)]
        medians[a] = float(np.median(ce)) if len(ce) else 20.
    val = []
    remaining = []
    for a in modes:
        group = frame[frame.adduct.eq(a)].sample(frac=1,random_state=21).drop_duplicates('inchikey14')
        rows = list(group[group.inchikey14.isin(strata[a])].itertuples(index=False))
        compiled = []
        offset = -256
        for offset in range(0,len(rows),256):
            compiled.extend(compile_rows(rows[offset:offset+256],medians))
            if len(compiled)>=1000:
                break
        val.extend(compiled[:1000])
        remaining.extend(rows[offset+256:])
    for offset in range(0,len(remaining),256):
        if len(val)>=2000:
            break
        val.extend(compile_rows(remaining[offset:offset+256],medians)[:2000-len(val)])
    assert len(val)==2000
    del frame,group,rows,compiled
    val_alias = set(st.loc[st.inchikey14.isin(val_keys),'key'])
    excluded = held|val_keys|set(st.loc[st.key.isin(val_alias),'inchikey14'])
    emit('DATA',f'holdout_excluded={len(held)}',f'internal_val_spectra={len(val)}',
         f'negative_weight=2.0',f'ce_pos={medians[modes[0]]:.3f}',f'ce_neg={medians[modes[1]]:.3f}')
    model = predictor.model
    model.train()
    criterion = GraphwiseKLLoss(reduction='mean')
    optim = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    best = val_loss(model,criterion,val)
    assert math.isfinite(best)
    bestfile = save_state('best',model)
    emit('VAL','step=0',f'loss={best:.8f}')
    step,molecules = 0,0
    f = pq.ParquetFile(parquet)
    started = time.monotonic()
    next_eval = started+1800
    cancel = False

    def chunks():
        for row_group in rng.permutation(f.num_row_groups):
            for rb in f.iter_batches(batch_size=2048,row_groups=[int(row_group)],columns=cols):
                b = rb.to_pandas()
                b = b[b.adduct.isin(modes)&b.inchikey14.notna()&~b.inchikey14.isin(excluded)]
                if not len(b):
                    continue
                b = b.iloc[rng.permutation(len(b))]
                assert not excluded.intersection(b.inchikey14)
                for j in range(0,len(b),128):
                    yield list(b.iloc[j:j+128].itertuples(index=False))

    def validate(epoch):
        nonlocal best,bestfile
        value = val_loss(model,criterion,val)
        emit('VAL',f'epoch={epoch}',f'step={step}',f'loss={value:.8f}',f'molecules={molecules}')
        if math.isfinite(value) and value<best:
            best = value
            bestfile = save_state('best',model)

    with ThreadPoolExecutor(max_workers=1) as workers:
        for epoch in range(1,5):
            data = iter(chunks())
            first = next(data,None)
            job = workers.submit(compile_rows,first,medians) if first else None
            while job is not None:
                got = job.result()
                if time.monotonic()>=TRAIN_END:
                    cancel = True
                    break
                nxt = next(data,None)
                job = workers.submit(compile_rows,nxt,medians) if nxt else None
                got += [r for r in got if r[0]]
                random.Random(21+step).shuffle(got)
                for j in range(0,len(got),BATCH):
                    if time.monotonic()>=TRAIN_END:
                        cancel = True
                        break
                    rows = got[j:j+BATCH]
                    progress = min(1.,max((epoch-1)/4,(time.monotonic()-started)/max(1.,TRAIN_END-started)))
                    lr = 1e-4*min(1.,(step+1)/500)*(.02+.98*.5*(1+math.cos(math.pi*progress)))
                    optim.param_groups[0]['lr'] = lr
                    optim.zero_grad(set_to_none=True)
                    loss = loss_for(model,criterion,rows,True)
                    if not torch.isfinite(loss):
                        loss = loss_for(model,criterion,rows,False)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'nonfinite fp32 loss at step {step}')
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(optim)
                    scaler.update()
                    step += 1
                    molecules += len(rows)
                    if step%1000==0:
                        emit('TRAIN',f'epoch={epoch}',f'step={step}',f'loss={loss.item():.8f}',f'lr={lr:.7g}')
                    if time.monotonic()>=next_eval and TRAIN_END-time.monotonic()>120:
                        validate(epoch)
                        next_eval = time.monotonic()+1800
                if cancel:
                    break
            if cancel:
                break
            validate(epoch)
    assert step>0
    final = save_state('final',model)
    del optim,scaler
    validate(epoch)
    emit('TRAIN_DONE',f'steps={step}',f'epochs_entered={epoch}',f'molecules={molecules}',
         f'wall_min={(time.monotonic()-START)/60:.3f}',f'best_val={best:.8f}')
    return bestfile,final


def gate(cohorts,best):
    end = START+4.44*3600
    base_model = predictor.model
    def score(r,other):
        ce = r['ce']
        energies = [ce] if 1<ce<=100 else [10.,20.,40.]
        a,b = [],[]
        for smi in r['smiles']:
            peaks = [predictor.predict(smi,r['adduct'],e) for e in energies]
            a.append(np.mean([np.mean(score_pair((r['spec']['mz'],r['spec']['it']),p)) for p in peaks]))
            b.append(np.mean([np.mean(score_pair((other['spec']['mz'],other['spec']['it']),p)) for p in peaks]))
        return np.asarray(a),np.asarray(b)
    data = {}
    for label,checkpoint in [('OS_V1',state),('TIMSTOF_BEST',best)]:
        base_model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        base_model.eval()
        for name,rows in cohorts.items():
            output = {}
            for i,r in enumerate(rows):
                if time.monotonic()>=end:
                    break
                try:
                    output[i] = score(r,rows[(i+1)%len(rows)])
                except (ValueError,RuntimeError,TypeError,KeyError,IndexError):
                    continue
            data[label,name] = output
    def rr(r,v):
        j = r['truth']
        if j<0:
            return 0.
        rank = 1+int(np.count_nonzero(np.delete(v,j)>=v[j]))
        return 1/rank if rank<=25 else 0.
    for name,rows in cohorts.items():
        pair = sorted(data['OS_V1',name].keys()&data['TIMSTOF_BEST',name].keys())
        for arm in ('OS_V1','TIMSTOF_BEST'):
            values = []
            for j in pair:
                r = rows[j]
                z,blind = data[arm,name][j]
                blend = r['base']+.5*zscore(z)
                locked = blend.copy()
                locked[np.argmax(r['base'])] = np.inf
                values.append([rr(r,v) for v in (r['base'],z,locked,blend,blind)])
            m = np.mean(values,axis=0) if values else np.full(5,np.nan)
            emit('GATE',f'cohort={name}',f'model={arm}',f'n={len(pair)}/{len(rows)}',
                 *(f'{k}={v:.6f}' for k,v in zip(('base_mrr','solo','blend_r2_25','blend_all','blind'),m)),
                 f'delta_spec={m[1]-m[-1]:.6f}')


def run_full():
    global predictor
    predictor = FioraSpectrumPredictor(state.parent,'cuda:0')
    torch.set_num_threads(1)
    cohorts = build_cohorts()
    avoid = {row['key'] for rows in cohorts.values() for row in rows}
    np.savez(WORK/'m21_gate_keys.npz',**{k:np.asarray([r['key'] for r in v]) for k,v in cohorts.items()})
    emit('COHORTS',*(f'{k}={len(v)}' for k,v in cohorts.items()),'protocol=m09_seed_and_observed_counts')
    gc.collect()
    torch.cuda.empty_cache()
    best,_ = train_full(parquet,avoid)
    gate(cohorts,best)
    emit('DONE',f'wall_min={(time.monotonic()-START)/60:.3f}')
