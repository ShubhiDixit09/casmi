"""Torch graph operators for the official FIORA OS v1.0.0 checkpoint."""

from functools import partial
import json
from pathlib import Path

import numpy as np

import torch


def global_mean_pool(x, batch, size=None):
    if batch is None:
        return x.mean(dim=0, keepdim=True)
    if size is None:
        size = int(batch.max()) + 1 if batch.numel() else 0
    sums = x.new_zeros((size, x.shape[-1])).index_add_(0, batch, x)
    counts = x.new_zeros(size).index_add_(0, batch, x.new_ones(batch.numel()))
    return sums / counts.clamp_min(1).unsqueeze(-1)


def rgcn_forward(layer, x, edge_index, edge_type):
    if edge_index.layout != torch.strided:
        raise ValueError("FIORA requires a dense COO edge index")
    if layer.aggr != "mean" or layer.num_bases is not None or layer.num_blocks is not None:
        raise ValueError("Expected FIORA's uncompressed relation-wise mean convolution")
    src, dst = edge_index
    out = x.new_zeros((len(x), layer.out_channels))
    for relation in range(layer.num_relations):
        use = edge_type == relation
        neighbors = global_mean_pool(x[src[use]], dst[use], size=len(x))
        out.add_(neighbors @ layer.weight[relation])
    if layer.root is not None:
        out.add_(x @ layer.root)
    if layer.bias is not None:
        out.add_(layer.bias)
    return out


def enable_torch_ops(model):
    """Replace graph math in a loaded official model without rewriting its weights."""
    layers = model.GNN_module.graph_layers
    if model.GNN_module.gnn_type != "RGCNConv" or len(layers) != 10:
        raise ValueError("Unexpected FIORA OS graph architecture")
    for layer in layers:
        if layer.num_relations != 4 or tuple(layer.weight.shape) != (4, 300, 300):
            raise ValueError("Unexpected FIORA OS convolution layout")
        layer.forward = partial(rgcn_forward, layer)
    for head in (model.edge_module, model.precursor_module):
        if head.pooling_func.__name__ != "global_mean_pool":
            raise ValueError("Expected mean readouts in FIORA OS")
        head.pooling_func = global_mean_pool
    return model


class FioraSpectrumPredictor:
    """Use official Python chemistry and decoding with native torch graph math.

    Put the pinned FIORA source on sys.path before constructing this adapter.
    The optional PyG C++ extensions are unnecessary.
    """

    def __init__(self, models, device="cpu", native_ops=True):
        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
        from fiora.GNN.FioraModel import FioraModel
        from fiora.MOL.Metabolite import Metabolite
        from fiora.MS.SimulationFramework import SimulationFramework

        models = Path(models)
        base = models / "fiora_OS_v1.0.0"
        params = json.loads(base.with_name(base.name + "_params.json").read_text(encoding="utf-8"))
        if params.get("version") != "FIORA OS v1.0.0" or params.get("training_library") != "MSnLib v7":
            raise ValueError("Expected the official MSnLib-only checkpoint")
        state = torch.load(base.with_name(base.name + "_state.pt"), map_location="cpu", weights_only=True)
        model = FioraModel(params)
        model.load_state_dict(state, strict=True)
        self.model = model.eval().to(device)
        if native_ops:
            enable_torch_ops(self.model)
        self.sim = SimulationFramework(None, dev=device)
        self.metabolite = Metabolite
        self.node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
        self.bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
        features = params["setup_features_categorical_set"]
        self.setup = CovariateFeatureEncoder(
            feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
            sets_overwrite=features,
        )
        self.rt = CovariateFeatureEncoder(
            feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=features
        )
        self.setup.normalize_features["collision_energy"]["max"] = 100.0
        self.setup.normalize_features["molecular_weight"]["max"] = 1000.0

    def predict(self, smiles, adduct, energy_ev):
        if adduct not in ("[M+H]+", "[M-H]-") or not 1 < energy_ev <= 100:
            raise ValueError("Expected a supported molecular ion and a collision energy in (1, 100] eV")
        mol = self.metabolite(smiles)
        mol.create_molecular_structure_graph()
        mol.compute_graph_attributes(self.node, self.bond)
        mol.add_metadata(dict(name="query", collision_energy=float(energy_ev), instrument="HCD",
                              precursor_mode=adduct), self.setup, self.rt)
        mol.fragment_MOL(depth=1)
        with torch.no_grad():
            result = self.sim.simulate_and_score(mol, self.model, "compiled_probsALL", query_peaks=None)["sim_peaks"]
        mz = np.asarray(result["mz"], dtype=float)
        it = np.asarray(result["intensity"], dtype=float)
        if not len(mz) or not np.isfinite(mz).all() or not np.isfinite(it).all() or (it < 0).any() or it.max() <= 0:
            raise ValueError("Invalid predicted spectrum")
        order = np.argsort(mz, kind="stable")
        return mz[order], it[order] / it.max()
