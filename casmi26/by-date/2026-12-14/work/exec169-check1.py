import csv
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean, pstdev

WORKER_SOURCE = 'SOURCE=\'"""Torch graph operators for the official FIORA OS v1.0.0 checkpoint."""\\n\\nfrom functools import partial\\nimport json\\nfrom pathlib import Path\\n\\nimport numpy as np\\n\\nimport torch\\n\\n\\ndef global_mean_pool(x, batch, size=None):\\n    if batch is None:\\n        return x.mean(dim=0, keepdim=True)\\n    if size is None:\\n        size = int(batch.max()) + 1 if batch.numel() else 0\\n    sums = x.new_zeros((size, x.shape[-1])).index_add_(0, batch, x)\\n    counts = x.new_zeros(size).index_add_(0, batch, x.new_ones(batch.numel()))\\n    return sums / counts.clamp_min(1).unsqueeze(-1)\\n\\n\\ndef rgcn_forward(layer, x, edge_index, edge_type):\\n    assert next(layer.parameters()).device == x.device\\n    if edge_index.layout != torch.strided:\\n        raise ValueError("FIORA requires a dense COO edge index")\\n    if layer.aggr != "mean" or layer.num_bases is not None or layer.num_blocks is not None:\\n        raise ValueError("Expected FIORA\\\'s uncompressed relation-wise mean convolution")\\n    src, dst = edge_index\\n    out = x.new_zeros((len(x), layer.out_channels))\\n    for relation in range(layer.num_relations):\\n        use = edge_type == relation\\n        neighbors = global_mean_pool(x[src[use]], dst[use], size=len(x))\\n        out.add_(neighbors @ layer.weight[relation])\\n    if layer.root is not None:\\n        out.add_(x @ layer.root)\\n    if layer.bias is not None:\\n        out.add_(layer.bias)\\n    return out\\n\\n\\ndef enable_torch_ops(model):\\n    """Replace graph math in a loaded official model without rewriting its weights."""\\n    layers = model.GNN_module.graph_layers\\n    if model.GNN_module.gnn_type != "RGCNConv" or len(layers) != 10:\\n        raise ValueError("Unexpected FIORA OS graph architecture")\\n    for layer in layers:\\n        if layer.num_relations != 4 or tuple(layer.weight.shape) != (4, 300, 300):\\n            raise ValueError("Unexpected FIORA OS convolution layout")\\n        layer.forward = partial(rgcn_forward, layer)\\n    for head in (model.edge_module, model.precursor_module):\\n        if head.pooling_func.__name__ != "global_mean_pool":\\n            raise ValueError("Expected mean readouts in FIORA OS")\\n        head.pooling_func = global_mean_pool\\n    return model\\n\\n\\nclass FioraSpectrumPredictor:\\n    """Use official Python chemistry and decoding with native torch graph math.\\n\\n    Put the pinned FIORA source on sys.path before constructing this adapter.\\n    The optional PyG C++ extensions are unnecessary.\\n    """\\n\\n    def __init__(self, params, checkpoint, device="cpu", native_ops=True):\\n        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder\\n        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder\\n        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder\\n        from fiora.GNN.FioraModel import FioraModel\\n        from fiora.MOL.Metabolite import Metabolite\\n        from fiora.MS.SimulationFramework import SimulationFramework\\n\\n        state = torch.load(checkpoint, map_location="cpu", weights_only=True)\\n        model = FioraModel(params)\\n        model.load_state_dict(state, strict=True)\\n        self.model = model.eval().to(device)\\n        if native_ops:\\n            enable_torch_ops(self.model)\\n        self.sim = SimulationFramework(None, dev=device)\\n        self.metabolite = Metabolite\\n        self.node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])\\n        self.bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])\\n        features = params["setup_features_categorical_set"]\\n        self.setup = CovariateFeatureEncoder(\\n            feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],\\n            sets_overwrite=features,\\n        )\\n        self.rt = CovariateFeatureEncoder(\\n            feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=features\\n        )\\n        self.setup.normalize_features["collision_energy"]["max"] = 100.0\\n        self.setup.normalize_features["molecular_weight"]["max"] = 1000.0\\n\\n    def predict(self, smiles, adduct, energy_ev):\\n        if adduct not in ("[M+H]+", "[M-H]-") or not 1 < energy_ev <= 100:\\n            raise ValueError("Expected a supported molecular ion and a collision energy in (1, 100] eV")\\n        mol = self.metabolite(smiles)\\n        mol.create_molecular_structure_graph()\\n        mol.compute_graph_attributes(self.node, self.bond)\\n        mol.add_metadata(dict(name="query", collision_energy=float(energy_ev), instrument="HCD",\\n                              precursor_mode=adduct), self.setup, self.rt)\\n        mol.fragment_MOL(depth=1)\\n        with torch.no_grad():\\n            result = self.sim.simulate_and_score(mol, self.model, "compiled_probsALL", query_peaks=None)["sim_peaks"]\\n        mz = np.asarray(result["mz"], dtype=float)\\n        it = np.asarray(result["intensity"], dtype=float)\\n        if not len(mz) or not np.isfinite(mz).all() or not np.isfinite(it).all() or (it < 0).any() or it.max() <= 0:\\n            raise ValueError("Invalid predicted spectrum")\\n        order = np.argsort(mz, kind="stable")\\n        return mz[order], it[order] / it.max()\\n\'\nimport os\nos.environ["CUDA_VISIBLE_DEVICES"]="0"\nimport hashlib\nimport json\nimport pickle\nimport subprocess\nimport sys\nimport time\nimport types\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\nimport torch\n\nroot = Path(\'/kaggle/input\')\ntorch.set_num_threads(2)\ntorch.manual_seed(18)\ndevice = os.environ.get(\'S2_WORKER_DEVICE\',\'cuda:0\')\nif device not in {\'cpu\',\'cuda:0\'} or (device == \'cuda:0\' and torch.cuda.device_count()!=1):\n    raise RuntimeError(f\'FIORA device {device} unavailable\')\n\nasset = Path(os.environ[\'FIORA_RUNTIME_DIR\'])\nmanifest = asset/\'manifest.json\'\nwith manifest.open(\'rb\') as stream:\n    assert hashlib.file_digest(stream,\'sha256\').hexdigest()==os.environ[\'FIORA_RUNTIME_MANIFEST_SHA\']\nimport tempfile\nsite = tempfile.mkdtemp(prefix=\'fiora_runtime_\')\nwheels = sorted((asset/\'wheels\').glob(\'*.whl\'))\nassert wheels and any(f\'cp{sys.version_info.major}{sys.version_info.minor}\' in p.name for p in wheels)\nsubprocess.run([sys.executable,\'-m\',\'pip\',\'install\',\'-q\',\'--no-index\',\'--no-deps\',\n                \'--target\',site,*map(str,wheels)],check=True,timeout=90)\nsys.path[:0] = [str(asset/\'source\'),site]\nimport fiora.visualization\nname = \'fiora.visualization.spectrum_visualizer\'\nsys.modules[name] = types.ModuleType(name)\nif __import__(\'importlib.util\').util.find_spec(\'dill\') is None:\n    sys.modules[\'dill\'] = pickle\nfrom rdkit import rdBase,RDLogger\nfrom torch_geometric.data import Batch\nfrom fiora.GNN.Losses import GraphwiseKLLoss\nfrom fiora.GNN.SpectralTrainer import SpectralTrainer\nRDLogger.DisableLog(\'rdApp.*\')\nassert rdBase.rdkitVersion==\'2026.03.3\'\nexec(SOURCE)\nbest=Path(os.environ[\'FIORA_FT_CHECKPOINT\'])\nwith best.open(\'rb\') as stream:\n    assert hashlib.file_digest(stream,\'sha256\').hexdigest()==\'f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8\'\n\n"""Paired spectrum scores for FIORA benchmark and its shuffled control."""\n\nimport numpy as np\nfrom scipy.optimize import linear_sum_assignment\nfrom scipy.special import xlogy\n\n\ndef clean_peaks(mz, intensity):\n    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)\n    if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:\n        raise ValueError("Expected aligned 1D peak arrays")\n    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)\n    return mz[good], intensity[good]\n\n\ndef score_pair(observed, predicted, ppm=10.):\n    """One-to-one Hungarian peak matching with sqrt-cosine and entropy."""\n    obs_mz, obs_it = clean_peaks(*observed)\n    pred_mz, pred_it = clean_peaks(*predicted)\n    if not len(obs_it) or not len(pred_it):\n        return 0., 0.\n    p, q = obs_it/obs_it.sum(), pred_it/pred_it.sum()\n    weights = np.sqrt(p[:, None]*q[None, :])\n    possible = np.abs(obs_mz[:, None]-pred_mz[None, :]) <= obs_mz[:, None] * ppm * 1e-6\n    rows, cols = linear_sum_assignment(np.where(possible, weights, 0.), maximize=True)\n    keep = possible[rows, cols]\n    rows, cols = rows[keep], cols[keep]\n    sqrt_cosine = float(weights[rows, cols].sum())\n    missing_p = np.ones(len(p), bool)\n    missing_q = np.ones(len(q), bool)\n    missing_p[rows] = False\n    missing_q[cols] = False\n    mixed = np.concatenate(((p[rows]+q[cols])*.5, p[missing_p]*.5, q[missing_q]*.5))\n    divergence = -xlogy(mixed, mixed).sum() + .5 * (xlogy(p,p).sum()+xlogy(q,q).sum())\n    entropy = float(np.clip(1. - divergence/np.log(2.), 0., 1.))\n    return sqrt_cosine, entropy\n\n\ndef deranged_controls(keys, seed):\n    """Reassign different molecules within the caller\'s one-adduct stratum."""\n    keys = list(keys)\n    if len(set(keys)) != len(keys) or len(keys) < 2:\n        raise ValueError("Blind control requires distinct molecule identities")\n    rng = np.random.default_rng(seed)\n    index = rng.permutation(len(keys))\n    return {keys[i]: keys[j] for i,j in zip(index, np.roll(index, 1))}\n\nfrom rdkit import Chem\nimport math\nfrom functools import lru_cache\n\nrequest,output=map(Path,sys.argv[1:3])\ndeadline=float(sys.argv[3])\npred=FioraSpectrumPredictor({\'param_tag\': \'default\', \'gnn_type\': \'RGCNConv\', \'depth\': 10, \'hidden_dimension\': 300, \'residual_connections\': False, \'layer_stacking\': True, \'embedding_aggregation\': \'concat\', \'embedding_dimension\': 300, \'subgraph_features\': True, \'pooling_func\': \'avg\', \'dense_layers\': 2, \'dense_dim\': 500, \'input_dropout\': 0.25, \'latent_dropout\': 0.25, \'node_feature_layout\': {\'symbol\': 10, \'num_hydrogen\': 5, \'ring_type\': 5}, \'edge_feature_layout\': {\'bond_type\': 4, \'ring_type\': 5}, \'static_feature_dimension\': 18, \'static_rt_feature_dimension\': 17, \'output_dimension\': 10, \'atom_features\': [\'bond_type\', \'ring_type\'], \'setup_features\': [\'collision_energy\', \'molecular_weight\', \'precursor_mode\', \'instrument\', \'element_composition\'], \'setup_features_categorical_set\': {\'instrument\': [\'HCD\'], \'precursor_mode\': [\'[M+H]+\', \'[M-H]-\', \'[M]+\', \'[M]-\']}, \'rt_features\': [\'molecular_weight\', \'precursor_mode\', \'instrument\', \'element_composition\'], \'prepare_additional_layers\': False, \'rt_supported\': False, \'ccs_supported\': False, \'version\': \'FIORA OS v1.0.0\', \'training_label\': \'compiled_probsALL\', \'version_number\': \'1.0.0\', \'training_library\': \'MSnLib v7\', \'comment\': \'This is an open-source FIORA model released on GitHub trained on the MSnLib v7.\', \'disclaimer\': \'No prediction software is perfect. Use with caution.\', \'layer_norm\': True},best,device)\npred.model.eval()\n\n@lru_cache(maxsize=2048)\ndef predict(s,ce):\n    try:\n        mol=Chem.MolFromSmiles(s)\n        if mol is None or len(Chem.GetMolFrags(mol))!=1 or mol.GetNumBonds()>60 or Chem.GetFormalCharge(mol)!=0:\n            return None\n        return pred.predict(s,\'[M-H]-\',ce)\n    except (RuntimeError,ValueError,TypeError,KeyError,IndexError,AttributeError):\n        return None\n\n\ndef pair_score(qm,qi,pm,pi):\n    import numpy as np\n    from scipy.optimize import linear_sum_assignment\n    qm,qi,pm,pi=map(lambda x:np.asarray(x,dtype=float),(qm,qi,pm,pi))\n    if not len(qi) or not len(pi):\n        return 0.,0.,0\n    qi=np.sqrt(np.maximum(qi,0));pi=np.sqrt(np.maximum(pi,0))\n    bounds=np.maximum(.01,qm[:,None]*20e-6)\n    ok=abs(qm[:,None]-pm[None,:])<=bounds\n    weights=qi[:,None]*pi[None,:]\n    left,right=linear_sum_assignment(np.where(ok,weights,0.),maximize=True)\n    keep=ok[left,right]\n    denom=max(np.linalg.norm(qi)*np.linalg.norm(pi),1e-12)\n    return float(weights[left[keep],right[keep]].sum()/denom),float(keep.sum()/len(qm)),int(keep.sum())\n\n\ndef score(s,r):\n    mo=[]\n    raw=[]\n    for ce in r[\'ce\']:\n        p=predict(s,ce)\n        if p is not None:\n            mo.append(score_pair((r[\'mz\'],r[\'it\']),p)[0])\n            raw.append(pair_score(r[\'mz\'],r[\'it\'],p[0],p[1]))\n    if not raw:\n        return None, dict(covered=False, cosine=None, ratio=None, matches=None)\n    cosine,ratio,matches=map(float,np.mean(raw,axis=0))\n    return float(np.mean(mo)), dict(covered=True, cosine=cosine, ratio=ratio, matches=matches)\n\nvalues={}\nraw_values={}\nskipped=0\nstart=time.monotonic()\nwith torch.no_grad():\n    for mid,row in json.loads(request.read_text()).items():\n        if time.time()>=deadline:\n            break\n        seq=[]\n        detail={}\n        for s in row[\'smiles\']:\n            if time.time()>=deadline:\n                break\n            old,raw=score(s,row[\'spec\'])\n            seq.append(old)\n            detail[s]=raw\n        if len(seq)==len(row[\'smiles\']):\n            values[mid]=seq\n            raw_values[mid]=detail\n            if mid==\'__s1_dryrun__\':\n                assert len(seq)==2 and all(s is not None and math.isfinite(s) for s in seq)\n                print(f\'SUB_S1_FIORA_DRYRUN|ckpt_loaded=True|dryrun_n=2|score_finite=True|dt_dryrun_s={time.monotonic()-start:.3f}|vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}\',flush=True)\n            skipped+=sum(v is None for v in seq)\n        if time.time()>=deadline:\n            break\ntmp=output.with_suffix(\'.tmp\')\ntmp.write_text(json.dumps(dict(scores=values,raw_scores=raw_values,skipped=skipped,secs=time.monotonic()-start),allow_nan=False))\ntmp.replace(output)\n'

def neg_queries(test):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    test=Path(test)
    cols=['molecule_id','adduct','ms2_mzs','ms2_normalized_intensities']
    if 'collision_energy_ev' in pq.ParquetFile(test).schema_arrow.names:
        cols.append('collision_energy_ev')
    f=pd.read_parquet(test,columns=cols)
    pos=set(f.loc[f.adduct.astype(str).str.endswith('+'),'molecule_id'].astype(str))
    out={}
    for r in f[f.adduct.eq('[M-H]-')].itertuples(index=False):
        mid=str(r.molecule_id)
        if mid in pos or mid in out:
            continue
        mz,it=np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
        if mz.shape!=it.shape:
            continue
        p=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
        if p.sum()<3:
            continue
        e=getattr(r,'collision_energy_ev',None)
        e=np.asarray(e if e is not None else [],float).reshape(-1)
        e=e[np.isfinite(e)&(e>1)&(e<=100)]
        out[mid]=dict(mz=mz[p].tolist(),it=it[p].tolist(),ce=[float(e.mean())] if len(e) else [20.,40.])
    return out,pos

def before_hour(start, hour, now):
    return now-start < hour*3600

def tail_rank(base, scores, eligible):
    if not eligible or len(base)<3 or len(scores)!=len(base)-1:
        return base,False
    valid=[s for s in scores if s is not None and math.isfinite(s)]
    if len(valid)<2 or (sd:=pstdev(valid))<1e-6:
        return base,False
    mean=fmean(valid)
    z=[max(-3.,min(3.,(s-mean)/sd)) if s is not None and math.isfinite(s) else 0. for s in scores]
    order=sorted(range(len(z)),key=lambda i:-math.log(i+2)+.30*z[i],reverse=True)
    return [base[0]]+[base[i+1] for i in order],True

def s1_fixture():
    b=['head','a','b','c']
    assert tail_rank(b,[0.,1.,3.],True)==(['head','c','a','b'],True)
    assert tail_rank(b,[0.,1.,3.],False)==(b,False)
    assert tail_rank(b,[2.,2.,2.],True)==(b,False)
    assert before_hour(100,8.35,101) and not before_hour(0,8.35,30100)

def fiora_hook(start, comp, library_max):
    t0=time.time()
    work=Path('/kaggle/working')
    path=work/'submission.csv'
    def read(p):
        with p.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            return fields,list(reader)
    fields,rows=read(path)
    sample_fields,sample=read(Path(comp)/'sample_submission.csv')
    ids=[r['molecule_id'] for r in rows]
    assert fields==sample_fields==['molecule_id','smiles'] and ids==[r['molecule_id'] for r in sample] and len(set(ids))==len(ids)
    def split(s):
        parts=s.split(';')
        assert 1<=len(parts)<=25 and all(p.strip() and p.strip().lower()!='nan' for p in parts)
        return parts
    for r in rows:split(r['smiles'])
    eligible={}
    scores={}
    scored=changed=0
    vram=0
    guard=not before_hour(start,8.35,time.time())
    if not guard:
        import torch
        import pandas as pd
        from rdkit import rdBase
        assert rdBase.rdkitVersion=='2026.03.3',rdBase.rdkitVersion
        gc.collect()
        torch.cuda.empty_cache()
        before=path.read_bytes()
        ev=pd.read_parquet(work/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max','processed'])
        live=ev.loc[ev.processed].assign(molecule_id=lambda f:f.molecule_id.astype(str)).groupby('molecule_id').library_max.max().to_dict()
        sim_path=work/'direct_lib_sim.json'
        sim=json.loads(sim_path.read_text()) if sim_path.is_file() else live
        lm=library_max(str(work),globals())
        asset_root=Path('/kaggle/input')
        runtime,=[p.parent for p in asset_root.rglob('manifest.json') if 'casmi26-fiora-runtime-mount' in p.parts and p.parent.name=='fiora_runtime']
        ckpt,=[p for p in asset_root.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts]
        test=Path(comp)/'test.parquet'
        raw=pd.read_parquet(test,columns=['molecule_id','adduct','ms2_mzs','ms2_normalized_intensities','collision_energy_ev'])
        probes,pos=neg_queries(test)
        for r in rows:
            q=r['molecule_id']
            lim,lib=sim.get(q),lm.get(q)
            if q in live and q not in pos and q in probes and lim is not None and lib is not None and math.isfinite(lim) and math.isfinite(lib) and lim<.80 and lib<.825:
                eligible[q]=split(r['smiles'])[1:25]
        if probes:
            dry=next(iter(probes.values()))
        else:
            dry=None
            for r in raw.itertuples(index=False):
                peaks=[(float(m),float(y)) for m,y in zip(r.ms2_mzs,r.ms2_normalized_intensities) if math.isfinite(m) and math.isfinite(y) and m>0 and y>0]
                if len(peaks)>=3:
                    mz,it=zip(*peaks)
                    dry=dict(mz=mz,it=it,ce=[20.,40.])
                    break
            assert dry is not None,'No usable preview spectrum'
        req={'__s1_dryrun__':dict(smiles=['O=C(O)c1ccccc1','CC(=O)Oc1ccccc1C(=O)O'],spec=dry)}
        req.update({q:dict(smiles=tail,spec=probes[q]) for q,tail in eligible.items() if len(tail)>=2})
        deadline=start+8.58*3600
        if time.time()+6>=deadline:
            guard=True
        else:
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                folder=Path(tmp)
                worker=folder/'worker.py'
                worker.write_text(WORKER_SOURCE,encoding='utf-8')
                inp,out=folder/'request.json',folder/'result.json'
                inp.write_text(json.dumps(req,allow_nan=False))
                env=dict(os.environ,FIORA_RUNTIME_DIR=str(runtime),FIORA_RUNTIME_MANIFEST_SHA='9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566',FIORA_FT_CHECKPOINT=str(ckpt),CUDA_VISIBLE_DEVICES='0')
                try:
                    job=subprocess.run([sys.executable,str(worker),str(inp),str(out),str(deadline-5)],env=env,timeout=max(1,deadline-time.time()),capture_output=True,text=True)
                except subprocess.TimeoutExpired:
                    guard=True
                else:
                    if job.stdout: print(job.stdout,end='',flush=True)
                    if job.returncode:raise RuntimeError(job.stderr[-6000:])
                    scores=json.loads(out.read_text())['scores']
                    probe=scores.pop('__s1_dryrun__',None)
                    assert probe is not None and len(probe)==2 and all(v is not None and math.isfinite(v) for v in probe)
                    guard=len(scores)<len(req)-1
            assert path.read_bytes()==before
        vram=round(max(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count()))/2**20)
        gc.collect()
        torch.cuda.empty_cache()
    result=[]
    for r in rows:
        q=r['molecule_id']
        old=r['smiles']
        base=split(old)
        new,ok=tail_rank(base,scores.get(q,[]),q in eligible)
        assert len(new)==len(base) and new[0]==base[0]
        value=';'.join(new) if new!=base else old
        assert q in eligible or value==old
        scored+=ok
        changed+=value!=old
        result.append({**r,'smiles':value})
    if changed:
        tmp=path.with_suffix('.s1-fiora.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(result)
        assert read(tmp)==(fields,result)
        os.replace(tmp,path)
    print(f'SUB_S1_FIORA_RECEIPT|total_mols={len(ids)}|eligible_neg_lt80={len(eligible)}|fiora_scored={scored}|fiora_changed={changed}|rank1_exact=True|ge80_byte_exact=True|time_guard_hit={guard}|dt_fiora_s={time.time()-t0:.3f}|elapsed_s={time.time()-start:.3f}|peak_vram_mib={vram}',flush=True)

s1_fixture()
fiora_hook(globals()['_S1_START_T0'],globals()['COMP'],globals()['_c2_libmax'])

