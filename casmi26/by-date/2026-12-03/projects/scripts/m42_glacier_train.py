"""Run inside the offline GLACIER subprocess environment."""
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

GL_SHA = '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafbe66f2ab397a12'


def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(job):
    clock = time.monotonic()
    deadline = min(clock+4.2*3600,float(job['train_deadline']))
    pkg = Path(job['pkg'])
    ckpt = pkg/'ckpt/glacier.pt'
    assert digest(ckpt)==GL_SHA
    spec = importlib.util.spec_from_file_location('m42_gl_runner',pkg/'gl_runner.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    log = runner.Log()
    runner.setup_env(SimpleNamespace(pkg=str(pkg),site=job['site'],wheels=job['wheels']),log)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from ms_pred.glacier.dataset import IntenDataset
    torch.manual_seed(42026)
    rng = np.random.default_rng(42026)
    assert torch.cuda.device_count()==2
    models = [runner.load_model(str(pkg),f'cuda:{i}',log) for i in range(2)]
    heads = [m.output_map for m in models]
    for h in heads:
        h.requires_grad_(True)
    params, replica = (list(h.parameters()) for h in heads)
    assert params and all(sum(x.numel() for x in m.parameters() if x.requires_grad)==
                          sum(x.numel() for x in h.parameters()) for m,h in zip(models,heads))
    feats = [runner.Featurizer(m,cache=160) for m in models]
    hp = torch.load(ckpt,map_location='cpu',weights_only=True)['hyper_parameters']
    train = job['train']
    held = set(job['held'])
    columns = ['inchikey14','normalized_smiles','molecular_formula','adduct',
               'instrument_type','precursor_mz','base_peak_intensity']
    meta = pd.read_parquet(train,columns=columns,filters=[('adduct','in',['[M+H]+','[M+Na]+'])])
    meta = meta[~meta.inchikey14.isin(held) & meta.instrument_type.str.contains('tims',case=False,na=False)]
    meta = meta.dropna(subset=columns).sort_values('base_peak_intensity',ascending=False)
    meta = meta.drop_duplicates('inchikey14')
    validation = set(rng.choice(np.asarray(sorted(meta.inchikey14.unique())),512,replace=False))
    pool = pd.read_parquet(job['pool'],columns=['smiles','mass']).sort_values('mass')
    pm = pool.mass.to_numpy()
    formulas = defaultdict(list)
    for r in meta.itertuples(index=False):
        if r.inchikey14 not in validation:
            formulas[r.molecular_formula].append((r.inchikey14,r.normalized_smiles))
    chosen = meta[meta.molecular_formula.map(lambda f:bool(formulas[f]))].sample(
        frac=1,random_state=42026).head(35000)
    rows = pd.read_parquet(train,columns=columns+['ms2_mzs','ms2_normalized_intensities','collision_energy_ev'],
                          filters=[('inchikey14','in',chosen.inchikey14.tolist()),
                                   ('adduct','in',['[M+H]+','[M+Na]+'])])
    rows = rows[rows.instrument_type.str.contains('tims',case=False,na=False)]
    rows = rows.sort_values('base_peak_intensity',ascending=False).drop_duplicates('inchikey14')
    assert not set(rows.inchikey14)&held

    def negatives(r):
        options = list(formulas[r.molecular_formula])[:48]
        center = r.precursor_mz - (1.007276 if r.adduct=='[M+H]+' else 22.989218)
        lo,hi = np.searchsorted(pm,[center*(1-1e-5),center*(1+1e-5)])
        options.extend((None,s) for s in pool.iloc[lo:hi].smiles.head(48))
        found,keys = [],held|validation|{r.inchikey14}
        for _,s in options:
            mol = Chem.MolFromSmiles(s)
            if mol is None or rdMolDescriptors.CalcMolFormula(mol)!=r.molecular_formula:
                continue
            mass = rdMolDescriptors.CalcExactMolWt(mol)
            if abs(mass-center)>center*1e-5:
                continue
            k = Chem.MolToInchiKey(mol)[:14]
            c = runner.canon(s)
            if k in keys or not c:
                continue
            found.append(c)
            keys.add(k)
            if len(found)==8:
                break
        return found

    training, valid = [], []
    for r in rows.sample(frac=1,random_state=42026).itertuples(index=False):
        if time.monotonic()>deadline-120:
            break
        ns = negatives(r)
        true = runner.canon(r.normalized_smiles)
        if true and ns and len(r.ms2_mzs)>=3:
            (valid if r.inchikey14 in validation else training).append((r,[true,*ns]))
        if len(training)>=8000 and len(valid)>=48:
            break
    assert len(training)>=32 and len(valid)>=12,(len(training),len(valid))
    valid = valid[:48]
    print(f'M42_GLCF|DATA|train={len(training)}|validation={len(valid)}|holdout_overlap=0',flush=True)

    def dense(mz,intensity,bins=20000):
        mz,intensity = mz.float(),intensity.float()
        valid = torch.isfinite(mz)&torch.isfinite(intensity)&(mz>0)&(mz<2000)
        ids = (mz.nan_to_num().clamp(0,1999.9)*10).long().clamp(0,bins-1)
        values = torch.where(valid,intensity.clamp_min(0),0.)
        return torch.zeros((*ids.shape[:-1],bins),device=ids.device).scatter_add(-1,ids,values)

    def loss(index, entry):
        r,ss = entry
        m,dev = models[index],f'cuda:{index}'
        ces = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float)
        ce = float(np.mean(ces[np.isfinite(ces)])) if np.isfinite(ces).any() else 40.
        batch = IntenDataset.collate_fn([feats[index].item(s,r.adduct,ce,'QTOF') for s in ss])
        b = runner._batch_to_device(batch,dev)
        with torch.autocast('cuda',dtype=torch.float16):
            pred = m(b['graphormer_input'],b['num_atoms'],b['adducts'],b['collision_engs'],
                     root_form_vecs=b['root_form_vecs'],masses=b['masses'],adduct_mass_shifts=b['adduct_mass_shifts'],
                     atom_form_vecs=b['atom_form_vecs'],adj_matrices=b['adj_matrices'],atom_hs=b['atom_hs'],
                     total_hs=b['total_hs'],instruments=b['instruments'] if m.embed_instrument else None)
        pair = pred['inten_pred_end_to_end']['output']
        ref = dense(torch.as_tensor(r.ms2_mzs,device=dev),torch.as_tensor(r.ms2_normalized_intensities,device=dev))
        sim = F.cosine_similarity(dense(pair[...,0],pair[...,1]),ref[None],dim=-1)
        return F.cross_entropy(sim[None]/.07,torch.zeros(1,dtype=torch.long,device=dev))+.3*(1-sim[0])

    steps = 24000
    opt = torch.optim.AdamW(params,lr=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')
    out = Path(job['out'])

    def save(name):
        path=out/f'glacier_cf_{name}.pt'
        torch.save({'hyper_parameters':hp,'state_dict':{k:v.cpu() for k,v in models[0].state_dict().items()}},path)
        print(f'M42_GLCF|SHA|{path.name}|{digest(path)}',flush=True)

    best = math.inf
    step = 0
    for i in range(steps):
        if time.monotonic()>deadline-120:
            break
        opt.zero_grad(set_to_none=True)
        heads[1].zero_grad(set_to_none=True)
        for device_idx in range(2):
            item = training[int(rng.integers(len(training)))]
            v = loss(device_idx,item)
            assert torch.isfinite(v), (i,device_idx)
            scaler.scale(v/2).backward()
        for a,b in zip(params,replica):
            assert a.grad is not None and b.grad is not None
            a.grad.add_(b.grad.to(a.device))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        schedule.step()
        with torch.no_grad():
            for a,b in zip(params,replica):
                b.copy_(a)
        step=i+1
        if step==1 or step%500==0:
            with torch.no_grad():
                val = float(np.mean([loss(0,r).item() for r in valid]))
            assert math.isfinite(val)
            print(f'M42_GLCF|STEP|step={step}|loss={v.item():.6f}|validation={val:.6f}',flush=True)
            if val<best:
                best=val
                save('best')
    assert step>0
    save('final')


if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text()))
