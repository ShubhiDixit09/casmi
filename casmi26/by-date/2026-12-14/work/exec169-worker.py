SOURCE='"""Torch graph operators for the official FIORA OS v1.0.0 checkpoint."""\n\nfrom functools import partial\nimport json\nfrom pathlib import Path\n\nimport numpy as np\n\nimport torch\n\n\ndef global_mean_pool(x, batch, size=None):\n    if batch is None:\n        return x.mean(dim=0, keepdim=True)\n    if size is None:\n        size = int(batch.max()) + 1 if batch.numel() else 0\n    sums = x.new_zeros((size, x.shape[-1])).index_add_(0, batch, x)\n    counts = x.new_zeros(size).index_add_(0, batch, x.new_ones(batch.numel()))\n    return sums / counts.clamp_min(1).unsqueeze(-1)\n\n\ndef rgcn_forward(layer, x, edge_index, edge_type):\n    assert next(layer.parameters()).device == x.device\n    if edge_index.layout != torch.strided:\n        raise ValueError("FIORA requires a dense COO edge index")\n    if layer.aggr != "mean" or layer.num_bases is not None or layer.num_blocks is not None:\n        raise ValueError("Expected FIORA\'s uncompressed relation-wise mean convolution")\n    src, dst = edge_index\n    out = x.new_zeros((len(x), layer.out_channels))\n    for relation in range(layer.num_relations):\n        use = edge_type == relation\n        neighbors = global_mean_pool(x[src[use]], dst[use], size=len(x))\n        out.add_(neighbors @ layer.weight[relation])\n    if layer.root is not None:\n        out.add_(x @ layer.root)\n    if layer.bias is not None:\n        out.add_(layer.bias)\n    return out\n\n\ndef enable_torch_ops(model):\n    """Replace graph math in a loaded official model without rewriting its weights."""\n    layers = model.GNN_module.graph_layers\n    if model.GNN_module.gnn_type != "RGCNConv" or len(layers) != 10:\n        raise ValueError("Unexpected FIORA OS graph architecture")\n    for layer in layers:\n        if layer.num_relations != 4 or tuple(layer.weight.shape) != (4, 300, 300):\n            raise ValueError("Unexpected FIORA OS convolution layout")\n        layer.forward = partial(rgcn_forward, layer)\n    for head in (model.edge_module, model.precursor_module):\n        if head.pooling_func.__name__ != "global_mean_pool":\n            raise ValueError("Expected mean readouts in FIORA OS")\n        head.pooling_func = global_mean_pool\n    return model\n\n\nclass FioraSpectrumPredictor:\n    """Use official Python chemistry and decoding with native torch graph math.\n\n    Put the pinned FIORA source on sys.path before constructing this adapter.\n    The optional PyG C++ extensions are unnecessary.\n    """\n\n    def __init__(self, params, checkpoint, device="cpu", native_ops=True):\n        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder\n        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder\n        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder\n        from fiora.GNN.FioraModel import FioraModel\n        from fiora.MOL.Metabolite import Metabolite\n        from fiora.MS.SimulationFramework import SimulationFramework\n\n        state = torch.load(checkpoint, map_location="cpu", weights_only=True)\n        model = FioraModel(params)\n        model.load_state_dict(state, strict=True)\n        self.model = model.eval().to(device)\n        if native_ops:\n            enable_torch_ops(self.model)\n        self.sim = SimulationFramework(None, dev=device)\n        self.metabolite = Metabolite\n        self.node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])\n        self.bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])\n        features = params["setup_features_categorical_set"]\n        self.setup = CovariateFeatureEncoder(\n            feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],\n            sets_overwrite=features,\n        )\n        self.rt = CovariateFeatureEncoder(\n            feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=features\n        )\n        self.setup.normalize_features["collision_energy"]["max"] = 100.0\n        self.setup.normalize_features["molecular_weight"]["max"] = 1000.0\n\n    def predict(self, smiles, adduct, energy_ev):\n        if adduct not in ("[M+H]+", "[M-H]-") or not 1 < energy_ev <= 100:\n            raise ValueError("Expected a supported molecular ion and a collision energy in (1, 100] eV")\n        mol = self.metabolite(smiles)\n        mol.create_molecular_structure_graph()\n        mol.compute_graph_attributes(self.node, self.bond)\n        mol.add_metadata(dict(name="query", collision_energy=float(energy_ev), instrument="HCD",\n                              precursor_mode=adduct), self.setup, self.rt)\n        mol.fragment_MOL(depth=1)\n        with torch.no_grad():\n            result = self.sim.simulate_and_score(mol, self.model, "compiled_probsALL", query_peaks=None)["sim_peaks"]\n        mz = np.asarray(result["mz"], dtype=float)\n        it = np.asarray(result["intensity"], dtype=float)\n        if not len(mz) or not np.isfinite(mz).all() or not np.isfinite(it).all() or (it < 0).any() or it.max() <= 0:\n            raise ValueError("Invalid predicted spectrum")\n        order = np.argsort(mz, kind="stable")\n        return mz[order], it[order] / it.max()\n'
import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import hashlib
import json
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path('/kaggle/input')
torch.set_num_threads(2)
torch.manual_seed(18)
device = os.environ.get('S2_WORKER_DEVICE','cuda:0')
if device not in {'cpu','cuda:0'} or (device == 'cuda:0' and torch.cuda.device_count()!=1):
    raise RuntimeError(f'FIORA device {device} unavailable')

asset = Path(os.environ['FIORA_RUNTIME_DIR'])
manifest = asset/'manifest.json'
with manifest.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==os.environ['FIORA_RUNTIME_MANIFEST_SHA']
import tempfile
site = tempfile.mkdtemp(prefix='fiora_runtime_')
wheels = sorted((asset/'wheels').glob('*.whl'))
assert wheels and any(f'cp{sys.version_info.major}{sys.version_info.minor}' in p.name for p in wheels)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',
                '--target',site,*map(str,wheels)],check=True,timeout=90)
sys.path[:0] = [str(asset/'source'),site]
import fiora.visualization
name = 'fiora.visualization.spectrum_visualizer'
sys.modules[name] = types.ModuleType(name)
if __import__('importlib.util').util.find_spec('dill') is None:
    sys.modules['dill'] = pickle
from rdkit import rdBase,RDLogger
from torch_geometric.data import Batch
from fiora.GNN.Losses import GraphwiseKLLoss
from fiora.GNN.SpectralTrainer import SpectralTrainer
RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion=='2026.03.3'
exec(SOURCE)
best=Path(os.environ['FIORA_FT_CHECKPOINT'])
with best.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'

"""Paired spectrum scores for FIORA benchmark and its shuffled control."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy


def clean_peaks(mz, intensity):
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Expected aligned 1D peak arrays")
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    return mz[good], intensity[good]


def score_pair(observed, predicted, ppm=10.):
    """One-to-one Hungarian peak matching with sqrt-cosine and entropy."""
    obs_mz, obs_it = clean_peaks(*observed)
    pred_mz, pred_it = clean_peaks(*predicted)
    if not len(obs_it) or not len(pred_it):
        return 0., 0.
    p, q = obs_it/obs_it.sum(), pred_it/pred_it.sum()
    weights = np.sqrt(p[:, None]*q[None, :])
    possible = np.abs(obs_mz[:, None]-pred_mz[None, :]) <= obs_mz[:, None] * ppm * 1e-6
    rows, cols = linear_sum_assignment(np.where(possible, weights, 0.), maximize=True)
    keep = possible[rows, cols]
    rows, cols = rows[keep], cols[keep]
    sqrt_cosine = float(weights[rows, cols].sum())
    missing_p = np.ones(len(p), bool)
    missing_q = np.ones(len(q), bool)
    missing_p[rows] = False
    missing_q[cols] = False
    mixed = np.concatenate(((p[rows]+q[cols])*.5, p[missing_p]*.5, q[missing_q]*.5))
    divergence = -xlogy(mixed, mixed).sum() + .5 * (xlogy(p,p).sum()+xlogy(q,q).sum())
    entropy = float(np.clip(1. - divergence/np.log(2.), 0., 1.))
    return sqrt_cosine, entropy


def deranged_controls(keys, seed):
    """Reassign different molecules within the caller's one-adduct stratum."""
    keys = list(keys)
    if len(set(keys)) != len(keys) or len(keys) < 2:
        raise ValueError("Blind control requires distinct molecule identities")
    rng = np.random.default_rng(seed)
    index = rng.permutation(len(keys))
    return {keys[i]: keys[j] for i,j in zip(index, np.roll(index, 1))}

from rdkit import Chem
import math
from functools import lru_cache

request,output=map(Path,sys.argv[1:3])
deadline=float(sys.argv[3])
pred=FioraSpectrumPredictor({'param_tag': 'default', 'gnn_type': 'RGCNConv', 'depth': 10, 'hidden_dimension': 300, 'residual_connections': False, 'layer_stacking': True, 'embedding_aggregation': 'concat', 'embedding_dimension': 300, 'subgraph_features': True, 'pooling_func': 'avg', 'dense_layers': 2, 'dense_dim': 500, 'input_dropout': 0.25, 'latent_dropout': 0.25, 'node_feature_layout': {'symbol': 10, 'num_hydrogen': 5, 'ring_type': 5}, 'edge_feature_layout': {'bond_type': 4, 'ring_type': 5}, 'static_feature_dimension': 18, 'static_rt_feature_dimension': 17, 'output_dimension': 10, 'atom_features': ['bond_type', 'ring_type'], 'setup_features': ['collision_energy', 'molecular_weight', 'precursor_mode', 'instrument', 'element_composition'], 'setup_features_categorical_set': {'instrument': ['HCD'], 'precursor_mode': ['[M+H]+', '[M-H]-', '[M]+', '[M]-']}, 'rt_features': ['molecular_weight', 'precursor_mode', 'instrument', 'element_composition'], 'prepare_additional_layers': False, 'rt_supported': False, 'ccs_supported': False, 'version': 'FIORA OS v1.0.0', 'training_label': 'compiled_probsALL', 'version_number': '1.0.0', 'training_library': 'MSnLib v7', 'comment': 'This is an open-source FIORA model released on GitHub trained on the MSnLib v7.', 'disclaimer': 'No prediction software is perfect. Use with caution.', 'layer_norm': True},best,device)
pred.model.eval()

@lru_cache(maxsize=2048)
def predict(s,ce):
    try:
        mol=Chem.MolFromSmiles(s)
        if mol is None or len(Chem.GetMolFrags(mol))!=1 or mol.GetNumBonds()>60 or Chem.GetFormalCharge(mol)!=0:
            return None
        return pred.predict(s,'[M-H]-',ce)
    except (RuntimeError,ValueError,TypeError,KeyError,IndexError,AttributeError):
        return None


def pair_score(qm,qi,pm,pi):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    qm,qi,pm,pi=map(lambda x:np.asarray(x,dtype=float),(qm,qi,pm,pi))
    if not len(qi) or not len(pi):
        return 0.,0.,0
    qi=np.sqrt(np.maximum(qi,0));pi=np.sqrt(np.maximum(pi,0))
    bounds=np.maximum(.01,qm[:,None]*20e-6)
    ok=abs(qm[:,None]-pm[None,:])<=bounds
    weights=qi[:,None]*pi[None,:]
    left,right=linear_sum_assignment(np.where(ok,weights,0.),maximize=True)
    keep=ok[left,right]
    denom=max(np.linalg.norm(qi)*np.linalg.norm(pi),1e-12)
    return float(weights[left[keep],right[keep]].sum()/denom),float(keep.sum()/len(qm)),int(keep.sum())


def score(s,r):
    mo=[]
    raw=[]
    for ce in r['ce']:
        p=predict(s,ce)
        if p is not None:
            mo.append(score_pair((r['mz'],r['it']),p)[0])
            raw.append(pair_score(r['mz'],r['it'],p[0],p[1]))
    if not raw:
        return None, dict(covered=False, cosine=None, ratio=None, matches=None)
    cosine,ratio,matches=map(float,np.mean(raw,axis=0))
    return float(np.mean(mo)), dict(covered=True, cosine=cosine, ratio=ratio, matches=matches)

values={}
raw_values={}
skipped=0
start=time.monotonic()
with torch.no_grad():
    for mid,row in json.loads(request.read_text()).items():
        if time.time()>=deadline:
            break
        seq=[]
        detail={}
        for s in row['smiles']:
            if time.time()>=deadline:
                break
            old,raw=score(s,row['spec'])
            seq.append(old)
            detail[s]=raw
        if len(seq)==len(row['smiles']):
            values[mid]=seq
            raw_values[mid]=detail
            skipped+=sum(v is None for v in seq)
        if time.time()>=deadline:
            break
tmp=output.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(scores=values,raw_scores=raw_values,skipped=skipped,secs=time.monotonic()-start),allow_nan=False))
tmp.replace(output)
