"""Bounded dual-T4 preflight for the 10,226-bit FPNet trainer."""
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
SEED = 20261126
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)
started = time.monotonic()
assert torch.cuda.device_count() == 2, torch.cuda.device_count()
print('Accelerators:', [torch.cuda.get_device_name(i) for i in range(2)], flush=True)

tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', str(wheel)], check=True)
code = next(p for p in ROOT.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
sys.path.insert(0, str(code.parent.parent))
from casmi import chem, fpnet
from casmi.spectra import merge_spectra

pool_dir = next(p.parent for p in ROOT.rglob('train_fp_sel.npy'))
fold_bits = next(p for p in ROOT.rglob('fp_bits.npy') if 'casmi26-fold-safe-fpnet' in p.parts)
bits = np.load(pool_dir/'fp_bits.npy', allow_pickle=False)
assert bits.shape == (10226,) and np.array_equal(bits, np.load(fold_bits, allow_pickle=False))
train_fp = np.load(pool_dir/'train_fp_sel.npy', mmap_mode='r')
pool_fp = np.load(pool_dir/'pool_fp.npy', mmap_mode='r')
st = pd.read_parquet(pool_dir/'train_structs.parquet', columns=['sid','inchikey14','key','formula','mass'])
pool = pd.read_parquet(pool_dir/'pool_meta.parquet', columns=['key','src','mass'])
assert train_fp.shape == (275810, 1279) and pool_fp.shape == (710701, 1279)
assert np.array_equal(st.sid, np.arange(len(st))) and st.inchikey14.is_unique
assert np.all(np.diff(pool.mass) >= 0)
print('Pinned bit order and SID-indexed fingerprint targets passed', flush=True)

parquet = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
labels = pd.read_parquet(parquet, columns=['inchikey14','ingest_lib']).drop_duplicates()
np_keys = set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'), 'inchikey14'])
coco_keys = set(st.loc[st.key.isin(set(pool.loc[pool.src.ge(2),'key'])), 'inchikey14'])
non180 = set(labels.loc[~labels.ingest_lib.isin(['enveda-180','enveda-np-examples']),'inchikey14'])
# Close the holdout over aliases of the scorer identity as well as raw InChIKey14.
score_by_raw = st.set_index('inchikey14').key.to_dict()
np_score = {score_by_raw[x] for x in np_keys if x in score_by_raw}
eligible = sorted(k for k in (coco_keys & non180) - np_keys if score_by_raw[k] not in np_score)
coco = {}
for k in rng.permutation(eligible):
    coco.setdefault(score_by_raw[k], str(k))
    if len(coco) == 500:
        break
assert len(np_keys) == 250 and len(coco) == 500
held_score = np_score | set(coco)
held = np_keys | set(coco.values()) | set(st.loc[st.key.isin(held_score),'inchikey14'])
split = {'np_examples': sorted(np_keys), 'coconut': sorted(coco.values()), 'excluded_aliases': sorted(held)}
(WORK/'val_split_v2.json').write_text(json.dumps(split, indent=2))
assert not (set(coco.values()) & np_keys)
print(f'Split: {len(np_keys)} NP, {len(coco)} COCONUT; {len(held)} raw identities excluded', flush=True)

cols = ['inchikey14','ingest_lib','adduct','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
sid_by_raw = st.set_index('inchikey14').sid.to_dict()
lib_count = labels.groupby('inchikey14').ingest_lib.nunique().to_dict()
enveda = set(labels.loc[labels.ingest_lib.eq('enveda-180'),'inchikey14'])
eligible_raw = set(sid_by_raw)-held
want = set()
for population in (sorted(eligible_raw & coco_keys), sorted(eligible_raw & enveda), sorted(eligible_raw & non180)):
    want.update(rng.choice(population, size=min(3500,len(population)), replace=False).tolist())
frame = pd.read_parquet(parquet, columns=cols, filters=[('inchikey14','in',list(want)),('adduct','in',['[M+H]+','[M-H]-'])])
views = defaultdict(list)
for row in frame.itertuples(index=False):
    if np.isfinite(row.precursor_mz) and len(row.ms2_mzs) >= 3:
        views[(row.inchikey14,row.adduct)].append(row)
del frame, labels
assert views and not ({key for key,_ in views} & held)
groups = {mode:[k for k in views if k[1] == mode] for mode in ('[M+H]+','[M-H]-')}
weights = {}
for mode, entries in groups.items():
    assert len(entries) >= 16
    w = np.array([2.5 if key in coco_keys else .4 if key in enveda and lib_count[key] == 1 else 1.
                  for key,_ in entries])
    weights[mode] = w / w.sum()
print('Smoke spectrum groups:', {k:len(v) for k,v in groups.items()}, flush=True)


def item(spectra, adduct):
    peaks = [(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities,float)) for r in spectra]
    mz,it = merge_spectra(peaks) if len(peaks) > 1 else peaks[0]
    prec = float(np.median([r.precursor_mz for r in spectra]))
    ce_arr = np.concatenate([np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1) for r in spectra])
    ce_arr = ce_arr[np.isfinite(ce_arr)]
    keep = rng.random(len(mz)) >= .05
    if keep.sum() >= 3:
        mz,it = mz[keep],it[keep]
    it = it*np.exp(rng.normal(0.,.08,len(it)))
    pm,pi = fpnet.prep_peaks(mz,it,prec)
    return dict(mz=pm,it=pi,prec=prec,adduct_ix=chem.adduct_index(adduct),
                ce=float(ce_arr.mean()) if len(ce_arr) else 0.,ce_known=float(bool(len(ce_arr))),
                n_merged=min(8,len(spectra)),mode=1. if adduct.endswith('+') else -1.)


mass = pool.mass.to_numpy()
pool_keys = pool.key.to_numpy()
sources = pool.src.to_numpy()
elements = ('C','H','N','O','P','S','F','Cl','Br','I')


def make_batch():
    items, positive, negatives, elem = [], [], [], []
    for adduct, entries in groups.items():
        for i in rng.choice(len(entries), 8, replace=False, p=weights[adduct]):
            key = entries[int(i)]
            sid = sid_by_raw[key[0]]
            r = st.iloc[sid]
            assert sid == r.sid and r.inchikey14 == key[0] and key[0] not in held
            spectra = views[key]
            chosen = [spectra[j] for j in rng.choice(len(spectra),min(4,len(spectra)),replace=False)]
            items.extend((item(chosen[:1],adduct),item(chosen,adduct)))
            m = r.mass
            lo,hi = np.searchsorted(mass,[m*(1-1e-5),m*(1+1e-5)])
            sel = np.arange(lo,hi)
            sel = sel[pool_keys[sel] != r.key]
            if not len(sel):
                lo,hi = np.searchsorted(mass,[m*(1-3e-5),m*(1+3e-5)])
                sel = np.arange(lo,hi)
                sel = sel[pool_keys[sel] != r.key]
            if not len(sel):
                # No mass-matched competitors: repeat the true tensor and zero its ranking contribution.
                neg = np.full(8,-1,dtype=int)
            else:
                w = np.where(sources[sel]>=2,2.5,1.)
                neg = rng.choice(sel,8,replace=True,p=w/w.sum())
            positive.append(train_fp[sid])
            negatives.append(neg)
            counts = chem.parse_formula(r.formula) or {}
            elem.append(np.log1p([counts.get(e,0) for e in elements]))
    ids = np.asarray(negatives)
    pos = torch.as_tensor(np.stack(positive),device='cuda')
    packed_neg = torch.as_tensor(pool_fp[np.maximum(ids,0)].copy(),device='cuda')
    return (fpnet.collate(items,'cuda'), fpnet.unpack_gpu(pos,10226),
            fpnet.unpack_gpu(packed_neg,10226), torch.as_tensor(np.stack(elem),device='cuda',dtype=torch.float32),
            torch.as_tensor(ids[:,0]>=0,device='cuda'))


class AmpForward(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self,*items):
        with torch.amp.autocast('cuda',dtype=torch.float16):
            return self.net(*items)


net = fpnet.FPNet(10226,d=512,layers=8,heads=8).cuda()
model = torch.nn.DataParallel(AmpForward(net), device_ids=[0,1])
optim = torch.optim.AdamW(net.parameters(),lr=3e-5)
scaler = torch.amp.GradScaler('cuda')
for step in range(1,101):
    if step == 6:
        torch.cuda.synchronize()
        measured = time.monotonic()
    x, pos, neg, elem, contrast = make_batch()
    z, y = model(*x)
    assert z.shape == (32,10226) and y.shape == (32,10)
    z = z.float().reshape(16,2,10226).mean(1)
    y = y.float().reshape(16,2,10).mean(1)
    logits = torch.einsum('bkn,bn->bk',torch.cat((pos[:,None,:],neg),1),z)
    rank = F.cross_entropy(logits,torch.zeros(16,device='cuda',dtype=torch.long),reduction='none')
    loss = (rank*contrast).sum()/contrast.sum().clamp_min(1)+F.binary_cross_entropy_with_logits(z,pos)+.1*F.smooth_l1_loss(y,elem)
    assert torch.isfinite(loss).item(), step
    optim.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optim)
    scaler.update()
    if step in (1,50,100):
        print(f'[preflight] step={step} loss={loss.item():.6f}',flush=True)
torch.cuda.synchronize()
print(f'Dual T4 end-to-end steps/s={95/(time.monotonic()-measured):.3f} global_views=32',flush=True)

path = WORK/'fpnet_v2_preflight.pt'
fpnet.save_ckpt(path,net,100,extra={'bit_sha256':hashlib.sha256(bits.tobytes()).hexdigest()})
ck = torch.load(path,map_location='cpu',weights_only=True)
assert (ck['nbits'],ck['d'],ck['layers'],ck['heads']) == (10226,512,8,8)
bank = fpnet.ModelBank([str(path)],device='cpu')
assert bank.nbits == 10226
print(f'PREFLIGHT PASS: weights_only and native ModelBank reload; wall={time.monotonic()-started:.1f}s',flush=True)
