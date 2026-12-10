import ast
import json
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
s=(here/'m07_preflight.py').read_text(encoding='utf-8')
s=s.replace('"""Bounded dual-T4 preflight for the 10,226-bit FPNet trainer."""','"""Held-out dual-T4 multi-view FPNet training."""')
start=s.index('want = set()')
end=s.index('assert views and',start)
s=s[:start]+'''import pyarrow.dataset as ds
dataset = ds.dataset(parquet)
scan = dataset.scanner(columns=cols, filter=ds.field('adduct').isin(['[M+H]+','[M-H]-']),
                       batch_size=8192, batch_readahead=2, fragment_readahead=1)
views = defaultdict(list)
for batch in scan.to_batches():
    frame = batch.to_pandas()
    frame = frame[frame.inchikey14.isin(eligible_raw)]
    for row in frame.itertuples(index=False):
        key = (row.inchikey14,row.adduct)
        if len(views[key]) < 6 and np.isfinite(row.precursor_mz) and len(row.ms2_mzs)>=3:
            views[key].append(row)
views = {k:v for k,v in views.items() if v}
del frame, labels
''' + s[end:]
s=s.replace('def item(spectra, adduct):','def item(spectra, adduct, augment=True):')
start=s.index('    keep = rng.random')
end=s.index('    pm,pi',start)
s=s[:start]+'    if augment:\n'+''.join('    '+line for line in s[start:end].splitlines(keepends=True))+s[end:]
s=s.replace("sources = pool.src.to_numpy()","sources = pool.src.to_numpy()\nfit_negative = ~np.isin(pool_keys, list(held_score))")
s=s.replace("sel = sel[pool_keys[sel] != r.key]", "sel = sel[(pool_keys[sel] != r.key) & fit_negative[sel]]")
s=s.replace("8, replace=False, p=weights","16, replace=False, p=weights")
s=s.replace("net = fpnet.FPNet", (here/'m07_validation.inc').read_text(encoding='utf-8') + "\n\nnet = fpnet.FPNet")
s=s[:s.index('for step in range(1,101):')]+'''
deadline = started+5.2*3600
hard_steps=82855
best=-np.inf
cached=None
history=[]
st0=time.monotonic()

def checkpoint(path, step):
    temporary=path.with_suffix('.tmp')
    fpnet.save_ckpt(temporary,net,step,extra={'bit_sha256':hashlib.sha256(bits.tobytes()).hexdigest()})
    torch.load(temporary,map_location='cpu',weights_only=True)
    os.replace(temporary,path)

step=0
while step<hard_steps and time.monotonic()<deadline-900:
    x,pos,neg,elem,contrast=make_batch()
    z,y=model(*x)
    assert z.shape==(64,10226) and y.shape==(64,10)
    z=z.float().reshape(32,2,10226).mean(1)
    y=y.float().reshape(32,2,10).mean(1)
    logit=torch.einsum('bkn,bn->bk',torch.cat((pos[:,None,:],neg),1),z)
    ranked=F.cross_entropy(logit,torch.zeros(len(pos),device='cuda',dtype=torch.long),reduction='none')
    loss=(ranked*contrast).sum()/contrast.sum().clamp_min(1)+F.binary_cross_entropy_with_logits(z,pos)+.1*F.smooth_l1_loss(y,elem)
    assert torch.isfinite(loss).item(),step
    optim.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optim)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    scaler.step(optim)
    scaler.update()
    step+=1
    progress=max(step/hard_steps,(time.monotonic()-started)/(5.2*3600))
    lr=3e-4*min(1.,(step+1)/2000)*(.02+.98*.5*(1+np.cos(np.pi*progress)))
    for g in optim.param_groups:
        g['lr']=lr
    if step in (1,50,100,500) or step%1000==0:
        print(f'[train] step={step} loss={loss.item():.5f} steps_per_s={step/(time.monotonic()-st0):.3f}',flush=True)
    if step%10000==0:
        checkpoint(WORK/'fpnet_v2_latest.pt',step)
        if cached is None:
            cached=setup_validation()
        score,rows=evaluate(cached,net,step)
        history.append(rows)
        (WORK/'fpnet_v2_metrics.json').write_text(json.dumps(history,indent=2))
        if score>best:
            best=score
            checkpoint(WORK/'fpnet_v2_holdout.pt',step)

checkpoint(WORK/'fpnet_v2_latest.pt',step)
if time.monotonic()<deadline:
    if cached is None:
        cached=setup_validation()
    score,rows=evaluate(cached,net,step)
    history.append(rows)
    (WORK/'fpnet_v2_metrics.json').write_text(json.dumps(history,indent=2))
    if score>best:
        checkpoint(WORK/'fpnet_v2_holdout.pt',step)
print(f'[done] steps={step} hours={(time.monotonic()-started)/3600:.3f}',flush=True)
'''
compile(ast.parse(s),'m07_full','exec')
dst=root/'train_fpnet_v2'
meta=json.loads((dst/'kernel-metadata.json').read_text(encoding='utf-8'))
meta.update(id='krishnaanchal/casmi-fpnet-v2-holdout',title='CASMI FPNet V2 Holdout')
n=dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},
       cells=[dict(cell_type='code',metadata={},source=s,execution_count=None,outputs=[])])
(dst/'notebook.ipynb').write_text(json.dumps(n),encoding='utf-8')
(dst/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('Full build compiled and validated')
