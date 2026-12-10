import collections
import functools
import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from numba import njit
import pandas as pd
import pyarrow.parquet as pq
import torch

START = time.monotonic()
ROOT = Path('/kaggle/input')
RNG = np.random.default_rng(20261125)


def asset(name, source=None):
    matches = [p for p in ROOT.rglob(name) if source is None or source in p.parts]
    if len(matches) != 1:
        raise FileNotFoundError(f'{name}: expected one asset, found {len(matches)}')
    return matches[0]


tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', str(wheel)], check=True)
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')


@functools.lru_cache(maxsize=60_000)
def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '', math.nan
    return Chem.MolToInchiKey(mol).split('-')[0], ExactMolWt(mol)


def table(title, rows):
    print(f'\n{title}\n{pd.DataFrame(rows).to_string(index=False)}', flush=True)


comp = asset('train.parquet', 'enveda-casmi26-molecule-id-mass-spectra') if any(
    'enveda-casmi26-molecule-id-mass-spectra' in p.parts for p in ROOT.rglob('train.parquet')
) else asset('train.parquet', 'enveda-CASMI26-molecule-id-mass-spectra')
columns = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz', 'ionization_mode',
           'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
train_index = pd.read_parquet(comp, columns=['ingest_lib', 'inchikey14'])
train_other = set(train_index.loc[train_index.ingest_lib.ne('enveda-np-examples'), 'inchikey14'].dropna())
examples = pd.read_parquet(comp, columns=columns, filters=[('ingest_lib', '=', 'enveda-np-examples')])
queries = list(examples.itertuples(index=False))
groups = {}
for q in queries:
    groups.setdefault(q.inchikey14, []).append(q)
print(f'NP examples: {len(groups)} distinct structures, {len(queries)} spectra; train overlap excludes the evaluation rows', flush=True)

vt = asset('vt_mass.npy', 'casmi26-vt0').parent
mass = np.load(vt / 'vt_mass.npy', mmap_mode='r')
offset = np.load(vt / 'vt_off.npy', mmap_mode='r')
raw = np.load(vt / 'vt_smiles.npy', mmap_mode='r')


def vt_smiles(i):
    return bytes(raw[int(offset[i]):int(offset[i + 1])]).decode('ascii')


priors = [np.load(asset(f'vt_lp_{name}.npy', 'casmi26-vtlp'), mmap_mode='r') for name in ('e1', 'g1', 'j1')]
assert all(p.shape == mass.shape for p in priors)
sample = RNG.choice(len(mass), size=min(500_000, len(mass)), replace=False)
sample_values = np.column_stack([p[sample] for p in priors]).astype(np.float64)
table('Probe A prior ranges', [dict(prior=name, shape=p.shape, minimum=float(np.nanmin(p)),
                                    maximum=float(np.nanmax(p)))
                                for name, p in zip(('e1', 'g1', 'j1'), priors)])
print('Probe A Pearson correlation, 500k rows (e1, g1, j1):\n', np.corrcoef(sample_values.T), flush=True)


def bounds(center, width, values):
    return np.searchsorted(values, center - width, 'left'), np.searchsorted(values, center + width, 'right')


candidate_sets = {}
comparisons = []
for key, spectra in groups.items():
    truth = spectra[0].normalized_smiles
    ident, neutral = identity(truth)
    if not ident or not np.isfinite(neutral):
        continue
    lo, hi = bounds(neutral, neutral * 15e-6 + 0.002, mass)
    if lo == hi:
        continue
    idx = np.arange(lo, hi)
    vals = np.column_stack([p[lo:hi] for p in priors]).astype(np.float64)
    order = idx[np.argsort(-vals[:, 0], kind='stable')[:80]]
    decoys = []
    seen = {ident}
    for i in order:
        smi = vt_smiles(i)
        decoy, _ = identity(smi)
        if decoy and decoy not in seen:
            decoys.append(smi)
            seen.add(decoy)
        if len(decoys) == 14:
            candidate_sets[key] = [truth] + decoys
            break
    # The VT tier excludes the source pool. Only actual VT members have measured prior values.
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(truth), isomericSmiles=False)
    aliases = {canonical, truth}
    data = bytes(raw[int(offset[lo]):int(offset[hi])])
    positive = None
    starts = offset[lo:hi+1] - offset[lo]
    for alias in aliases:
        token = alias.encode('ascii')
        pos = data.find(token)
        while pos >= 0:
            row = np.searchsorted(starts, pos)
            if row < len(starts)-1 and starts[row] == pos and starts[row+1] == pos+len(token):
                positive = int(lo + row)
                break
            pos = data.find(token, pos+1)
        if positive is not None:
            break
    if positive is None:
        continue
    draw = RNG.choice(idx[idx != positive], size=min(64, len(idx) - 1), replace=False)
    draw = [i for i in draw if identity(vt_smiles(i))[0] not in ('', ident)]
    if draw:
        diffs = vals[positive - lo] - vals[np.asarray(draw) - lo]
        diffs = np.column_stack([diffs, diffs.mean(axis=1)])
        comparisons.append(((diffs > 0) + 0.5 * (diffs == 0)).mean(axis=0))
table('Probe A matched VT truth vs window decoys', [
    dict(prior=name, matched_groups=len(comparisons), all_groups=len(groups),
         pairwise_win=float(np.mean(comparisons, axis=0)[i]) if comparisons else 'NA')
    for i, name in enumerate(('e1', 'g1', 'j1', 'equal_blend'))])


def mode(value):
    return 1 if str(value).lower().startswith('pos') else -1


def collate_groups(grp_list):
    fs = [f for _, _, fl in grp_list for f in fl]
    sizes = [len(fl) for _, _, fl in grp_list]
    nn_ = np.array([f["node_cat"].shape[0] for f in fs], dtype=np.int32)
    ne = np.array([f["edge"].shape[0] for f in fs], dtype=np.int32)
    npk = np.array([f["peak_x"].shape[0] for f in fs], dtype=np.int32)
    shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
    edge = np.concatenate([f["edge"] for f in fs], 0).astype(np.int64) + np.repeat(shift, ne)[:, None]
    P = int(npk.max())
    Pdim = fs[0]["peak_x"].shape[1]
    peak_x = np.zeros((len(fs), P, Pdim), dtype=np.float32)
    peak_mask = np.zeros((len(fs), P), dtype=bool)
    rr = np.repeat(np.arange(len(fs)), npk)
    cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
    peak_x[rr, cc] = np.concatenate([f["peak_x"] for f in fs], 0)
    peak_mask[rr, cc] = True
    def _T(a, dt=torch.float32): return torch.as_tensor(np.ascontiguousarray(a)).to(dev, dt)
    batch = dict(
        node_cat=_T(np.concatenate([f["node_cat"] for f in fs]).astype(np.int64), torch.long),
        node_x=_T(np.concatenate([f["node_x"] for f in fs]).astype(np.float32)),
        edge=_T(edge, torch.long),
        edge_cat=_T(np.concatenate([f["edge_cat"] for f in fs]).astype(np.int64), torch.long),
        edge_x=_T(np.concatenate([f["edge_x"] for f in fs]).astype(np.float32)),
        peak_x=_T(peak_x), peak_mask=_T(peak_mask, torch.bool),
        glob_x=_T(np.stack([f["glob_x"] for f in fs]).astype(np.float32)),
        graph=_T(np.repeat(np.arange(len(fs)), nn_).astype(np.int64), torch.long),
        n_graphs=len(fs),
    )
    return batch, sizes

@torch.inference_mode()
def score_groups(net, grp_list, bs=32):
    net.eval()
    all_scores = []
    for i in range(0, len(grp_list), bs):
        sub = grp_list[i:i + bs]
        b, sizes = collate_groups(sub)
        logits = net(b).float().cpu().numpy()
        off = 0
        for sz in sizes:
            all_scores.append(logits[off:off + sz])
            off += sz
    return all_scores

def eval_mrr(score_lists):
    mrrs, t1s = [], []
    for sc in score_lists:
        rk = 1 + int(np.sum(sc[1:] >= sc[0]))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        t1s.append(float(rk == 1))
    return float(np.mean(mrrs)), float(np.mean(t1s))

def znorm(v):
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / (sd if sd > 1e-8 else 1.0)


fr = asset('fr_model.pt', 'casmi26-fr3to25-clean').parent
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(1)
tmp = tempfile.TemporaryDirectory(prefix='probe_frnet_')
def module(name):
    dst = Path(tmp.name) / (name + '.py')
    shutil.copy2(fr / dst.name, dst)
    spec = importlib.util.spec_from_file_location('probe_' + name, dst)
    md = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = md
    spec.loader.exec_module(md)
    return md
def network(md, path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    args = ck['args']
    net = md.FRNet(d=int(args.get('d', 128)), layers=int(args.get('layers', 5)), no_frag=bool(args.get('no_frag', False))).to(dev)
    net.load_state_dict(ck['state'])
    return net.eval()

holdouts = list(ROOT.rglob('fr_model_np_d192_holdout.pt'))
if not holdouts:
    print('Probe C skipped: holdout absent')
else:
    assert len(holdouts) == 1
    full = torch.load(asset('fr_model_np_d192.pt'), map_location='cpu', weights_only=True)
    assert (full['args']['d'], full['args']['layers']) == (192, 6)
    print(f"Checkpoint CPU weights_only load: d=192 layers=6 epoch={full['ep']}", flush=True)
    del full
    ff, md = module('fragfeat'), module('model')
    assert ff.HAVE_NUMBA and ff.warmup()
    pub, ours = network(md, fr / 'fr_model.pt'), network(md, holdouts[0])
    evaluation = []
    for key, candidates in candidate_sets.items():
        spectra = [dict(mz=np.asarray(q.ms2_mzs, dtype=float), it=np.asarray(q.ms2_normalized_intensities, dtype=float),
                        adduct=q.adduct, mode=mode(q.ionization_mode), prec=float(q.precursor_mz))
                   for q in groups[key] if q.adduct in ff.USABLE_ADDUCTS and np.isfinite(q.precursor_mz)]
        spec = ff.merge_spectra(spectra) if spectra else None
        if spec is None:
            continue
        query_table = ff.query_table(spec)
        feats = [ff.featurize(spec, query_table, smi) for smi in candidates]
        if all(f is not None for f in feats):
            evaluation.append((key, None, feats))
    rows = []
    if evaluation:
        ps, os = score_groups(pub, evaluation, bs=8), score_groups(ours, evaluation, bs=8)
        ens = [0.5 * znorm(a) + 0.5 * znorm(b) for a, b in zip(ps, os)]
        for name, scores in [('Public d128', ps), ('Ours d192 holdout', os), ('Ens2x', ens)]:
            mrr, t1 = eval_mrr(scores)
            rows.append(dict(model=name, scored=len(scores), eligible=len(groups), MRR_at_25=mrr, Top1=t1))
    print(f'Probe C pool coverage: {len(candidate_sets)}/{len(groups)}; all 15 features available for {len(evaluation)}')
    table('Probe C FRNet comparison', rows)


PROTON = 1.007276
ADDUCT = {'[M+H]+': PROTON, '[M+NH4]+': 18.033823, '[M-H2O+H]+': PROTON - 18.010565,
          '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201,
          '[M+C2H4O2-H]-': 59.013853}


def peaks(m, v):
    m, v = np.asarray(m, dtype=float), np.asarray(v, dtype=float)
    good = np.isfinite(m) & np.isfinite(v) & (m > 0) & (v > 0)
    m, v = m[good], np.sqrt(v[good])
    order = np.argsort(m)
    return m[order], v[order] / max(np.linalg.norm(v), 1e-12)


@njit
def cosine(query, ref):
    qm, qa = query
    rm, ra = ref
    pairs = []
    for i in range(len(qm)):
        low = np.searchsorted(rm, qm[i] - .015)
        high = np.searchsorted(rm, qm[i] + .015, side='right')
        for j in range(low, high):
            pairs.append((qa[i]*ra[j], i, j))
    pairs.sort(reverse=True)
    seen_q = np.zeros(len(qm), np.bool_)
    seen_r = np.zeros(len(rm), np.bool_)
    score, count = 0., 0
    for value, i, j in pairs:
        if not seen_q[i] and not seen_r[j]:
            seen_q[i] = True
            seen_r[j] = True
            score += value
            count += 1
    return score, count


def nist(series):
    return series.astype(str).str.contains('NIST', case=False, na=False)


def cleaned(frame, provenance):
    reject = nist(frame[provenance])
    if 'name' in frame:
        reject |= frame['name'].astype(str).str.contains('NIST14|from NIST', case=False, na=False)
    print(f'{provenance}: excluded {int(reject.sum())}/{len(frame)} NIST rows')
    return ~reject.to_numpy()


def add_source(frame, keep, smiles_col, ion_col, get_peaks, mass_only=False):
    exact = pd.to_numeric(frame.get('exact_mass', pd.Series(np.nan, index=frame.index)), errors='coerce').to_numpy()
    ions = frame[ion_col].map(mode).to_numpy()
    additions = frame.get('adduct', pd.Series('', index=frame.index)).fillna('').astype(str).to_numpy()
    if mass_only:
        additions = np.where(ions > 0, '[M+H]+', '[M-H]-')
        precursor = exact + ions * PROTON
    else:
        precursor = pd.to_numeric(frame.precursor_mz, errors='coerce').to_numpy()
    delta = np.array([ADDUCT.get(a, np.nan) for a in additions])
    neutral = np.where(np.isfinite(exact) & (exact > 0), exact, precursor - delta)
    smiles = frame[smiles_col].to_numpy()
    for i in np.flatnonzero(keep & np.isfinite(precursor) & (precursor > 0)):
        smi = smiles[i]
        if isinstance(smi, str) and smi:
            refs.append((precursor[i], neutral[i], ions[i], additions[i], smi, get_peaks, i))


refs = []
a = asset('ext_meta.parquet', 'casmi26-extlib-gnps-full').parent
af = pd.read_parquet(a/'ext_meta.parquet')
am, ai = (np.load(a/name, mmap_mode='r') for name in ('ext_mz.npy', 'ext_in.npy'))
mass_file = a/'ext_mass.parquet'
if mass_file.exists():
    af['exact_mass'] = pd.read_parquet(mass_file)['exact_mass'].to_numpy()
add_source(af, cleaned(af, 'source_library'), 'normalized_smiles', 'ionization_mode', lambda i: (am[i], ai[i]))
b = asset('spectra.parquet', 'casmi-2026-spectral-library-massbankharmonized')
bf = pd.read_parquet(b)
bk = ~bf.is_casmi_subset.astype(bool).to_numpy()
for field in ('source', 'source_library'):
    if field in bf:
        bk &= cleaned(bf, field)
add_source(bf, bk, 'smiles', 'ion_mode', lambda i: (bf.mzs.iat[i], bf.intensities.iat[i]), mass_only=True)
c = asset('ext2_meta.parquet', 'casmi26-extlib2').parent
cf = pd.read_parquet(c/'ext2_meta.parquet')
co, cm, ci = (np.load(c/name, mmap_mode='r') for name in ('ext2_offsets.npy','ext2_mz_flat.npy','ext2_in_flat.npy'))


def c_peaks(i):
    stop = co[i + 1] if i + 1 < len(co) else len(cm)
    return cm[co[i]:stop], ci[co[i]:stop]


add_source(cf, cleaned(cf, 'source'), 'normalized_smiles' if 'normalized_smiles' in cf else 'smiles',
           'ionization_mode', c_peaks)


@functools.lru_cache(maxsize=45_000)
def ref_peaks(reader, index):
    return peaks(*reader(index))


def build_index(field, cross):
    records = sorted((r for r in refs if np.isfinite(r[field]) and (not cross or r[3] in ADDUCT)),
                     key=lambda r: r[field])
    return np.fromiter((r[field] for r in records), dtype=float), records


report = []
for label, cross in (('strict', False), ('cross-adduct', True)):
    masses, index = build_index(int(cross), cross)
    outcomes = collections.defaultdict(list)
    for key, spectra in groups.items():
        best = (0., '')
        for q in spectra:
            qi = mode(q.ionization_mode)
            if cross and q.adduct not in ADDUCT:
                continue
            center = q.precursor_mz - (ADDUCT[q.adduct] if cross else 0.)
            if not np.isfinite(center):
                continue
            lo, hi = bounds(center, center*(12e-6 if cross else 10e-6) + .002, masses)
            qpeaks = peaks(q.ms2_mzs, q.ms2_normalized_intensities)
            for _, _, ri, ra, smi, reader, row in index[lo:hi]:
                if qi != ri:
                    continue
                score, count = cosine(qpeaks, ref_peaks(reader, row))
                if count < 4 or score <= best[0]:
                    continue
                ident, exact_mass = identity(smi)
                if ident and (not cross or abs(exact_mass-center) <= center*15e-6):
                    best = (score, ident)
        outcomes['all'].append((key, best))
        outcomes['in_other_train' if key in train_other else 'outside_other_train'].append((key, best))
    for population in ('all', 'in_other_train', 'outside_other_train'):
        rows = outcomes[population]
        tiers = [('tier1', .80, 1.01)] if cross else [('tier1', .80, 1.01), ('tier2', .72, .80)]
        for tier, low, high in tiers:
            predictions = [(truth, guess) for truth, (score, guess) in rows if low <= score < high]
            correct = sum(t == g for t,g in predictions)
            wrong = len(predictions) - correct
            report.append(dict(mode=label, stratum=population, tier=tier, correct=correct, wrong=wrong,
                               calls=len(predictions), total=len(rows), net=correct-wrong))
table('Probe B reference matching', report)
print(f'Probe A/C/B wall time {time.monotonic()-START:.1f}s', flush=True)


print(f'M02 wall time {time.monotonic()-START:.1f}s', flush=True)
