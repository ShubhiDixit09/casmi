
def report(arms,prefix,comparator=None):
    rng=np.random.default_rng(60)
    for cohort,keys in [('ALL_UNSEEN',COHORT_KEYS),('NP_VT15',NP_KEYS)]:
        ids=sorted(keys)
        blind_ids=[q for q in ids if q in paired]
        for name,results in arms.items():
            a,b=np.array([results.get(q,(0,0,0,0,0))[:2] for q in ids]).T
            real,blind=np.array([results[q][1:3] for q in blind_ids]).T
            d=b-a
            boot=rng.integers(len(ids),size=(1000,len(ids)))
            lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
            extra=''
            if comparator is not None:
                delta=b-np.array([comparator.get(q,0.) for q in ids])
                x,y=np.quantile(delta[boot].mean(1),[.025,.975])
                extra=f'|linear_lo={x:.6f}|linear_hi={y:.6f}'
            t=np.mean([results.get(q,(0,0,0,0,0))[3] for q in ids])
            print(f'{prefix}|cohort={cohort}|arm={name}|n={len(ids)}|base_mrr25={a.mean():.6f}|mrr25={b.mean():.6f}|blind_n={len(blind_ids)}|blind_mrr25={blind.mean():.6f}|delta_spec={(real-blind).mean():.6f}|rescues={(d>0).sum()}|damages={(d<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|ranks2_5_delta={t:.6f}{extra}',flush=True)
def rr(order,truth):
    return 1/(order.index(truth)+1) if truth in order[:25] else 0.

wheel=one('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel')
if hashlib.sha256(wheel.read_bytes()).hexdigest()!='9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3': raise ValueError('RDKit wheel checksum mismatch')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheel)],check=True,timeout=90)
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def install_analog_sources():
    folder = WORK / "m54_analog_sources"
    folder.mkdir(exist_ok=True)
    sys.path.insert(0,str(folder))
    (folder/'analog_core.py').write_text('"""Analog channel core: spectral library, mass-shift neighbours, analog generation and ranker features.\n\nShared by the offline tools (analog_eval / analog_rank) and the Kaggle overlay cell, so both run identical code.\nA query is a list of spectra `(adduct, precursor_mz, mz[], it[])` with peaks from `top_peaks`.\n"""\nfrom __future__ import annotations\n\nfrom dataclasses import dataclass, field\n\nimport numba\nimport numpy as np\nimport pandas as pd\nfrom rdkit import Chem\nfrom rdkit.Chem.Descriptors import ExactMolWt\n\nfrom analog_gen import all_deltas, edit_paths, generate\n\nADDUCT_MASS = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003289,\n               "[M-2H2O+H]+": -35.013854, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,\n               "[M-H]-": -1.007276, "[M-H2O-H]-": -19.01784, "[M+CH2O2-H]-": 44.998201,\n               "[M+Cl]-": 34.969402}\nTOPK = 30\nFRAG_TOL = 0.02\nPREC_TOL = 0.012\nMIN_SCORE = 0.5\nMIN_MATCH = 4\nTOP_NEIGHBOURS = 8\nMAX_QUERY_SPECTRA = 6\nFEATS = ["n_nb", "max_sc", "sum_sc", "min_rank", "max_nm", "min_steps", "n_alt", "frag", "frag_rank",\n         "frag_gap", "n_cands", "path_code", "q_best_sc", "sc_gap", "atoms"]\nPATH_CODES = ["+Ac", "+C-Hex", "+Caff", "+Coum", "+Fer", "+Gall", "+GlcA", "+H2", "+H2O", "+Hex", "+Mal", "+Me",\n              "+O-Prenyl", "+OH", "+OMe", "+Pen", "+Prenyl", "+SO3", "+dHex", "-Ac", "-Caff", "-Coum", "-Fer",\n              "-Gall", "-GlcA", "-H2", "-H2O", "-Hex", "-Mal", "-Me", "-OH", "-OMe", "-Pen", "-Prenyl", "-SO3",\n              "-dHex"]\n\n\ndef top_peaks(mzs, its, prec):\n    mzs = np.asarray(mzs, dtype=np.float64)\n    its = np.asarray(its, dtype=np.float64)\n    keep = mzs < prec - 0.5\n    mzs, its = mzs[keep], its[keep]\n    if len(mzs) > TOPK:\n        idx = np.argpartition(-its, TOPK)[:TOPK]\n        mzs, its = mzs[idx], its[idx]\n    order = np.argsort(mzs)\n    mzs, its = mzs[order], np.sqrt(its[order])\n    n = np.linalg.norm(its)\n    return mzs.astype(np.float32), (its / n if n > 0 else its).astype(np.float32)\n\n\n@numba.njit(cache=True)\ndef modcos(mz1, it1, mz2, it2, shift, tol):\n    n1, n2 = len(mz1), len(mz2)\n    sc = np.empty(n1 * n2)\n    ii = np.empty(n1 * n2, np.int64)\n    jj = np.empty(n1 * n2, np.int64)\n    k = 0\n    for i in range(n1):\n        for j in range(n2):\n            if abs(mz1[i] - mz2[j]) <= tol or abs(mz1[i] - mz2[j] - shift) <= tol:\n                sc[k] = it1[i] * it2[j]\n                ii[k] = i\n                jj[k] = j\n                k += 1\n    order = np.argsort(-sc[:k])\n    u1 = np.zeros(n1, np.bool_)\n    u2 = np.zeros(n2, np.bool_)\n    tot = 0.0\n    nm = 0\n    for o in order:\n        if not u1[ii[o]] and not u2[jj[o]]:\n            u1[ii[o]] = True\n            u2[jj[o]] = True\n            tot += sc[o]\n            nm += 1\n    return tot, nm\n\n\n@dataclass\nclass Library:\n    prec: np.ndarray\n    struct: np.ndarray\n    adduct: np.ndarray\n    off: np.ndarray\n    mz: np.ndarray\n    it: np.ndarray\n    structs: pd.DataFrame  # ik14, smiles, mass\n    add_codes: dict\n    by_adduct: dict = field(default_factory=dict)\n\n    def __post_init__(self):\n        for a in np.unique(self.adduct):\n            rows = np.where(self.adduct == a)[0]\n            rows = rows[np.argsort(self.prec[rows])]\n            self.by_adduct[int(a)] = (rows, self.prec[rows])\n\n    def peaks(self, r):\n        return self.mz[self.off[r]:self.off[r + 1]], self.it[self.off[r]:self.off[r + 1]]\n\n\ndef struct_masses(smiles) -> np.ndarray:\n    out = np.full(len(smiles), np.nan)\n    for i, s in enumerate(smiles):\n        m = Chem.MolFromSmiles(s)\n        if m is not None:\n            out[i] = ExactMolWt(m)\n    return out\n\n\ndef library_from_npz(prefix: str) -> Library:\n    z = np.load(prefix + ".npz")\n    structs = pd.read_parquet(prefix + "_structs.parquet")\n    structs["mass"] = struct_masses(structs.smiles)\n    adds = pd.read_parquet(prefix + "_adducts.parquet")\n    return Library(z["prec"], z["struct"], z["adduct"], z["off"], z["mz"], z["it"], structs,\n                   dict(zip(adds.name, adds.code)))\n\n\ndef library_from_parquet(path: str, skip_libs=("enveda-180",)) -> Library:\n    import pyarrow.parquet as pq\n\n    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs",\n            "ms2_normalized_intensities"]\n    pf = pq.ParquetFile(path)\n    sidx, aidx, smiles = {}, {}, []\n    prec, struct, add, offs, mzl, itl = [], [], [], [0], [], []\n    for g in range(pf.num_row_groups):\n        df = pf.read_row_group(g, columns=cols).to_pandas()\n        df = df[~df.ingest_lib.isin(skip_libs)]\n        for r in df.itertuples(index=False):\n            m, i = top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)\n            if len(m) < 3:\n                continue\n            s = sidx.get(r.inchikey14)\n            if s is None:\n                s = sidx[r.inchikey14] = len(sidx)\n                smiles.append(r.normalized_smiles)\n            prec.append(r.precursor_mz)\n            struct.append(s)\n            add.append(aidx.setdefault(r.adduct, len(aidx)))\n            mzl.append(m)\n            itl.append(i)\n            offs.append(offs[-1] + len(m))\n        del df\n    structs = pd.DataFrame({"ik14": list(sidx), "smiles": smiles})\n    structs["mass"] = struct_masses(structs.smiles)\n    return Library(np.array(prec), np.array(struct, np.int32), np.array(add, np.int16), np.array(offs, np.int64),\n                   np.concatenate(mzl), np.concatenate(itl), structs, aidx)\n\n\nDELTAS = all_deltas()\n\n\ndef neighbours(lib: Library, qspecs, exclude_struct: int = -1, deltas=None):\n    """Top neighbour structures by modified cosine whose mass shift matches an edit path.\n\n    Returns [(struct, score, n_matched, delta_mass)], best first.\n    """\n    deltas = DELTAS if deltas is None else deltas\n    excluded = {exclude_struct} if isinstance(exclude_struct, int) else exclude_struct\n    smass = lib.structs.mass.to_numpy()\n    best = {}\n    for adduct, p, qm, qi in qspecs[:MAX_QUERY_SPECTRA]:\n        a = lib.add_codes.get(adduct)\n        if adduct not in ADDUCT_MASS or a not in lib.by_adduct:\n            continue\n        mt = p - ADDUCT_MASS[adduct]\n        rows, precs = lib.by_adduct[a]\n        for d in deltas:\n            lo, hi = np.searchsorted(precs, [p - d - PREC_TOL, p - d + PREC_TOL])\n            for r in rows[lo:hi]:\n                s = int(lib.struct[r])\n                if s in excluded or abs((mt - smass[s]) - d) > max(0.006, 1e-5 * mt):\n                    continue\n                lm, li = lib.peaks(r)\n                sc, nm = modcos(qm, qi, lm, li, p - lib.prec[r], FRAG_TOL)\n                if nm >= MIN_MATCH and sc >= MIN_SCORE and sc > best.get(s, (0, 0, 0))[0]:\n                    best[s] = (sc, nm, mt - smass[s])\n    return [(s, *v) for s, v in sorted(best.items(), key=lambda kv: -kv[1][0])[:TOP_NEIGHBOURS]]\n\n\ndef direct_match(lib: Library, qspecs, exclude_struct: int = -1):\n    """Best plain cosine against library spectra of the same adduct and precursor (class-1 evidence)."""\n    nb = neighbours(lib, qspecs, exclude_struct, deltas=[0.0])\n    return (nb[0][1], nb[0][0]) if nb else (0.0, -1)\n\n\nfrom functools import lru_cache\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\n\n_tautomer = rdMolStandardize.TautomerEnumerator()\n\n@lru_cache(maxsize=120000)\ndef ik14(smi: str):\n    m = Chem.MolFromSmiles(smi)\n    return Chem.MolToInchiKey(_tautomer.Canonicalize(m))[:14] if m is not None else None\n\n\ndef generate_candidates(lib: Library, nb) -> pd.DataFrame:\n    rows, cache = [], {}\n    for rank, (ns, sc, nm, d) in enumerate(nb):\n        for path in edit_paths(d, 0.006):\n            for smi in generate(lib.structs.smiles[ns], path):\n                if smi not in cache:\n                    cache[smi] = ik14(smi)\n                if cache[smi] is not None and cache[smi] != lib.structs.ik14[ns]:\n                    rows.append((cache[smi], smi, rank, sc, nm, int(ns), "/".join(path), len(path)))\n    return pd.DataFrame(rows, columns=["ik14", "smiles", "nb_rank", "nb_sc", "nb_nm", "nb", "path", "steps"])\n\n\ndef frag_spectra(qspecs):\n    return [dict(mz=m.astype(float), it=i.astype(float) ** 2, adduct=a, prec=float(p),\n                 mode=1 if a.endswith("+") else -1) for a, p, m, i in qspecs[:MAX_QUERY_SPECTRA]]\n\n\ndef features(cands: pd.DataFrame, qspecs, frag_cache=None) -> pd.DataFrame:\n    """One row per candidate ik14 of a single query, with the FEATS columns."""\n    import frag_rescore as fr\n\n    g = cands.groupby("ik14")\n    f = g.agg(smiles=("smiles", "first"), n_nb=("nb", "nunique"), max_sc=("nb_sc", "max"),\n              sum_sc=("nb_sc", "sum"), min_rank=("nb_rank", "min"), max_nm=("nb_nm", "max"),\n              min_steps=("steps", "min"), path=("path", "first")).reset_index()\n    alt = cands.groupby(["nb", "path"]).ik14.transform("nunique")\n    f = f.merge(cands.assign(alt=alt).groupby("ik14").alt.min().rename("n_alt").reset_index(), on="ik14")\n    sc = fr.score_molecule(frag_spectra(qspecs), list(f.smiles), cache=frag_cache)\n    f["frag"] = [np.nan if v is None else v for v in sc]\n    f["frag_rank"] = f.frag.rank(ascending=False)\n    f["frag_gap"] = f.frag - f.frag.max()\n    f["n_cands"] = len(f)\n    f["q_best_sc"] = f.max_sc.max()\n    f["sc_gap"] = f.max_sc - f.q_best_sc\n    f["atoms"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in f.smiles]\n    f["path_code"] = pd.Categorical(f.path.str.split("/").str[0].str.replace(r"\\(.*\\)", "", regex=True),\n                                    categories=PATH_CODES)\n    return f\n\n\n',encoding="utf-8")
    (folder/'analog_gen.py').write_text('"""Generate structural analogs of a known molecule that match a target neutral mass.\n\nEdits are common natural-product biotransformations (hydroxylation, methylation, glycosylation,\nacylation, reduction, ...) applied at every chemically valid site. Used to propose candidates\nfor test molecules that are not in any database (novelty class 3).\n"""\nfrom __future__ import annotations\n\nimport itertools\nfrom dataclasses import dataclass\n\nfrom rdkit import Chem, RDLogger\nfrom rdkit.Chem.Descriptors import ExactMolWt\n\nRDLogger.DisableLog("rdApp.*")\n\nMAX_PRODUCTS_PER_STEP = 400\n\n\n@dataclass(frozen=True)\nclass AddEdit:\n    """Attach `frag` (atom 0 bonds to the parent) to a parent atom matching `site` that carries an H."""\n    name: str\n    frag: str\n    site: str  # SMARTS for the parent atom (single atom)\n\n\n@dataclass(frozen=True)\nclass RemoveEdit:\n    """Delete atoms of `smarts` except atom 0 (the parent anchor); anchor gets the H back."""\n    name: str\n    smarts: str\n\n\nHEXOSE = "C1OC(CO)C(O)C(O)C1O"\nPENTOSE = "C1OCC(O)C(O)C1O"\nDEOXYHEX = "C1OC(C)C(O)C(O)C1O"\nGLCA = "C1OC(C(=O)O)C(O)C(O)C1O"\n\nOH_SITE = "[OX2H1]"\nCH_SITE = "[#6;!H0]"\nNH_SITE = "[NX3;!H0]"\n\nADD_EDITS = [\n    AddEdit("+OH", "O", "[#6;!H0;!$([#6]=O);!$([#6]O)]"),\n    AddEdit("+Me(O)", "C", OH_SITE),\n    AddEdit("+Me(N)", "C", NH_SITE),\n    AddEdit("+Me(c)", "C", "[c;H1]"),\n    AddEdit("+OMe", "OC", "[c;H1]"),\n    AddEdit("+Me(C)", "C", "[CX4;!H0]"),\n    AddEdit("+Hex", HEXOSE, OH_SITE),\n    AddEdit("+Pen", PENTOSE, OH_SITE),\n    AddEdit("+dHex", DEOXYHEX, OH_SITE),\n    AddEdit("+GlcA", GLCA, OH_SITE),\n    AddEdit("+C-Hex", HEXOSE, "[c;H1]"),\n    AddEdit("+Ac", "C(C)=O", OH_SITE),\n    AddEdit("+Mal", "C(=O)CC(=O)O", OH_SITE),\n    AddEdit("+Coum", "C(=O)C=Cc1ccc(O)cc1", OH_SITE),\n    AddEdit("+Caff", "C(=O)C=Cc1ccc(O)c(O)c1", OH_SITE),\n    AddEdit("+Fer", "C(=O)C=Cc1ccc(O)c(OC)c1", OH_SITE),\n    AddEdit("+Gall", "C(=O)c1cc(O)c(O)c(O)c1", OH_SITE),\n    AddEdit("+Prenyl", "CC=C(C)C", "[c;H1]"),\n    AddEdit("+O-Prenyl", "CC=C(C)C", OH_SITE),\n    AddEdit("+SO3", "S(=O)(=O)O", OH_SITE),\n]\n\nREMOVE_EDITS = [\n    RemoveEdit("-OH", "[#6][OX2H1]"),\n    RemoveEdit("-Me(O)", "[OX2][CH3]"),\n    RemoveEdit("-Me(N)", "[NX3][CH3]"),\n    RemoveEdit("-Me(c)", "c[CH3]"),\n    RemoveEdit("-OMe", "[#6][OX2][CH3]"),\n    RemoveEdit("-Me(C)", "[CX4][CH3]"),\n    RemoveEdit("-Hex", "[OX2,c]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),\n    RemoveEdit("-Pen", "[OX2]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),\n    RemoveEdit("-dHex", "[OX2]-[CH1;R1]1O[CH1;R1]([CH3])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),\n    RemoveEdit("-GlcA", "[OX2]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),\n    RemoveEdit("-Ac", "[OX2][CX3](=O)[CH3]"),\n    RemoveEdit("-Mal", "[OX2][CX3](=O)[CH2][CX3](=O)[OH]"),\n    RemoveEdit("-Coum", "[OX2][CX3](=O)C=Cc1ccc([OH])cc1"),\n    RemoveEdit("-Caff", "[OX2][CX3](=O)C=Cc1ccc([OH])c([OH])c1"),\n    RemoveEdit("-Fer", "[OX2][CX3](=O)C=Cc1ccc([OH])c(O[CH3])c1"),\n    RemoveEdit("-Gall", "[OX2][CX3](=O)c1cc([OH])c([OH])c([OH])c1"),\n    RemoveEdit("-Prenyl", "[c,O][CH2][CH]=C([CH3])[CH3]"),\n    RemoveEdit("-SO3", "[OX2]S(=O)(=O)[OH]"),\n]\n\nREMOVE_PATTERNS = {e.name: Chem.MolFromSmarts(e.smarts) for e in REMOVE_EDITS}\nSITE_PATTERNS = {e.name: Chem.MolFromSmarts(e.site) for e in ADD_EDITS}\nFRAG_MOLS = {e.name: Chem.MolFromSmiles(e.frag) for e in ADD_EDITS}\nBOND_EDITS = ["+H2", "-H2", "+H2O", "-H2O"]\nSPECIAL_EDITS = {"+H2(CO)", "-H2(CO)", "+CH2(ch)", "-CH2(ch)"}\n# groups that may move to another site (same-mass positional isomers): path (+X, -X)\nMOVABLE = {"OH", "Me(O)", "Me(c)", "Me(C)", "OMe", "Hex", "Pen", "dHex", "GlcA", "Ac", "Mal", "Coum", "Caff", "Fer", "Gall",\n           "Prenyl", "SO3"}\n\n\ndef _mass(smi: str) -> float:\n    return ExactMolWt(Chem.MolFromSmiles(smi))\n\n\nEDIT_MASS = {e.name: _mass(e.frag) - 2 * 1.007825032 for e in ADD_EDITS}\nEDIT_MASS.update({e.name: -EDIT_MASS["+" + e.name[1:]] if "+" + e.name[1:] in EDIT_MASS else None\n                  for e in REMOVE_EDITS})\nEDIT_MASS["-Me(c)"] = -EDIT_MASS["+Me(c)"]\nEDIT_MASS["-Prenyl"] = -EDIT_MASS["+Prenyl"]\nEDIT_MASS["-Me(C)"] = -EDIT_MASS["+Me(C)"]\nEDIT_MASS.update({"+H2": 2.015650064, "-H2": -2.015650064, "+H2O": 18.010564684, "-H2O": -18.010564684,\n                  "+H2(CO)": 2.015650064, "-H2(CO)": -2.015650064, "+CH2(ch)": 14.015650064,\n                  "-CH2(ch)": -14.015650064})\nALL_EDITS = list(EDIT_MASS)\n\n\ndef _finish(rw: Chem.RWMol) -> str | None:\n    try:\n        m = rw.GetMol()\n        Chem.SanitizeMol(m)\n        smi = Chem.MolToSmiles(m)\n        return smi if "." not in smi else None\n    except Exception:\n        return None\n\n\ndef _apply_add(mol: Chem.Mol, edit: AddEdit) -> set[str]:\n    out = set()\n    frag = FRAG_MOLS[edit.name]\n    for (a,) in mol.GetSubstructMatches(SITE_PATTERNS[edit.name], uniquify=True, maxMatches=200):\n        combo = Chem.RWMol(Chem.CombineMols(mol, frag))\n        anchor = combo.GetAtomWithIdx(a)\n        anchor.SetNoImplicit(False)\n        if anchor.GetNumExplicitHs() > 0:\n            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() - 1)\n        combo.AddBond(a, mol.GetNumAtoms(), Chem.BondType.SINGLE)\n        smi = _finish(combo)\n        if smi:\n            out.add(smi)\n    return out\n\n\ndef _apply_remove(mol: Chem.Mol, name: str) -> set[str]:\n    out = set()\n    for match in mol.GetSubstructMatches(REMOVE_PATTERNS[name], uniquify=True, maxMatches=200):\n        rw = Chem.RWMol(mol)\n        anchor = rw.GetAtomWithIdx(match[0])\n        if anchor.GetIsAromatic() and anchor.GetSymbol() == "N":\n            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() + 1)\n        for idx in sorted(match[1:], reverse=True):\n            rw.RemoveAtom(idx)\n        smi = _finish(rw)\n        if smi:\n            out.add(smi)\n    return out\n\n\ndef _apply_bond(mol: Chem.Mol, name: str) -> set[str]:\n    out = set()\n    for b in mol.GetBonds():\n        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()\n        if b.GetIsAromatic() or a1.GetSymbol() != "C" or a2.GetSymbol() != "C":\n            continue\n        bt = b.GetBondType()\n        if name == "+H2" and bt == Chem.BondType.DOUBLE:\n            rw = Chem.RWMol(mol)\n            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)\n        elif name == "-H2" and bt == Chem.BondType.SINGLE and a1.GetTotalNumHs() and a2.GetTotalNumHs():\n            rw = Chem.RWMol(mol)\n            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)\n        elif name == "+H2O" and bt == Chem.BondType.DOUBLE:\n            rw = Chem.RWMol(mol)\n            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)\n            o = rw.AddAtom(Chem.Atom(8))\n            rw.AddBond(a1.GetIdx(), o, Chem.BondType.SINGLE)\n        elif name == "-H2O" and bt == Chem.BondType.SINGLE and a2.GetTotalNumHs():\n            oh = [n for n in a1.GetNeighbors() if n.GetSymbol() == "O" and n.GetTotalNumHs() == 1]\n            if not oh:\n                continue\n            rw = Chem.RWMol(mol)\n            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)\n            rw.RemoveAtom(oh[0].GetIdx())\n        else:\n            continue\n        for a in rw.GetAtoms():\n            a.SetNoImplicit(False)\n            a.SetNumExplicitHs(0) if not a.GetIsAromatic() else None\n        smi = _finish(rw)\n        if smi:\n            out.add(smi)\n    return out\n\n\nADD_BY_NAME = {e.name: e for e in ADD_EDITS}\n\n\ndef _apply_special(mol: Chem.Mol, name: str) -> set[str]:\n    """Carbonyl reduction/oxidation and CH2 insertion/deletion in acyclic carbon chains."""\n    out = set()\n    if name in ("+H2(CO)", "-H2(CO)"):\n        for b in mol.GetBonds():\n            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()\n            if a1.GetSymbol() == "O":\n                a1, a2 = a2, a1\n            if a1.GetSymbol() != "C" or a2.GetSymbol() != "O" or b.GetIsAromatic():\n                continue\n            if name == "+H2(CO)" and b.GetBondType() == Chem.BondType.DOUBLE and a2.GetDegree() == 1                     and not any(n.GetSymbol() in "ON" and n.GetIdx() != a2.GetIdx() for n in a1.GetNeighbors()):\n                rw = Chem.RWMol(mol)\n                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)\n            elif name == "-H2(CO)" and b.GetBondType() == Chem.BondType.SINGLE and a2.GetTotalNumHs() == 1                     and a2.GetDegree() == 1 and a1.GetTotalNumHs() >= 1 and not a1.GetIsAromatic():\n                rw = Chem.RWMol(mol)\n                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)\n            else:\n                continue\n            for a in (rw.GetAtomWithIdx(a1.GetIdx()), rw.GetAtomWithIdx(a2.GetIdx())):\n                a.SetNoImplicit(False)\n                a.SetNumExplicitHs(0)\n            smi = _finish(rw)\n            if smi:\n                out.add(smi)\n    elif name == "+CH2(ch)":\n        for b in mol.GetBonds():\n            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()\n            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing() or a1.GetSymbol() != "C"                     or a2.GetSymbol() != "C" or a1.GetIsAromatic() or a2.GetIsAromatic():\n                continue\n            rw = Chem.RWMol(mol)\n            rw.RemoveBond(a1.GetIdx(), a2.GetIdx())\n            c = rw.AddAtom(Chem.Atom(6))\n            rw.AddBond(a1.GetIdx(), c, Chem.BondType.SINGLE)\n            rw.AddBond(c, a2.GetIdx(), Chem.BondType.SINGLE)\n            smi = _finish(rw)\n            if smi:\n                out.add(smi)\n    elif name == "-CH2(ch)":\n        for a in mol.GetAtoms():\n            if a.GetSymbol() != "C" or a.IsInRing() or a.GetDegree() != 2 or a.GetTotalNumHs() != 2:\n                continue\n            n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]\n            if any(mol.GetAtomWithIdx(n).GetSymbol() != "C" for n in (n1, n2)):\n                continue\n            rw = Chem.RWMol(mol)\n            rw.AddBond(n1, n2, Chem.BondType.SINGLE)\n            rw.RemoveAtom(a.GetIdx())\n            smi = _finish(rw)\n            if smi:\n                out.add(smi)\n    return out\n\n\ndef apply_edit(smi: str, name: str) -> set[str]:\n    mol = Chem.MolFromSmiles(smi)\n    if mol is None:\n        return set()\n    if name in ADD_BY_NAME:\n        res = _apply_add(mol, ADD_BY_NAME[name])\n    elif name in REMOVE_PATTERNS:\n        res = _apply_remove(mol, name)\n    elif name in SPECIAL_EDITS:\n        res = _apply_special(mol, name)\n    else:\n        res = _apply_bond(mol, name)\n    if len(res) > MAX_PRODUCTS_PER_STEP:\n        res = set(sorted(res)[:MAX_PRODUCTS_PER_STEP])\n    return res\n\n\ndef edit_paths(delta: float, tol: float, max_steps: int = 2) -> list[tuple[str, ...]]:\n    """Edit sequences whose summed mass equals `delta` within `tol` (order-free, no self-inverse pairs)."""\n    paths = []\n    for k in range(1, max_steps + 1):\n        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):\n            if abs(sum(EDIT_MASS[c] for c in combo) - delta) <= tol:\n                names = {c[1:] for c in combo}\n                inverse = [n for n in names if "+" + n in combo and "-" + n in combo]\n                if inverse and not (k == 2 and inverse[0] in MOVABLE):\n                    continue\n                paths.append(combo)\n    return paths\n\n\ndef generate(smi: str, path: tuple[str, ...]) -> set[str]:\n    cur = {smi}\n    for name in path:\n        nxt = set()\n        for s in cur:\n            nxt |= apply_edit(s, name)\n        cur = nxt\n        if not cur:\n            break\n    return cur\n\n\ndef all_deltas(max_steps: int = 2) -> list[float]:\n    vals = []\n    for k in range(1, max_steps + 1):\n        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):\n            vals.append(sum(EDIT_MASS[c] for c in combo))\n    return sorted(set(round(v, 5) for v in vals))\n',encoding="utf-8")
    (folder/'frag_rescore.py').write_text('"""Untrained MetFrag-lite re-scorer: how much MS/MS intensity a candidate\'s <=2-bond-cleavage fragments explain.\n\nIndependent of pv.py (same idea as pv.fragment_masses / explain_score_adduct, new code): enumerate the neutral masses\nof the connected pieces left after removing 1 or 2 bonds of the heavy-atom graph (implicit H stay on their atom),\nremember the fewest cleavages that give each mass, then match every peak against\n`neutral fragment + dh*H + charge carrier` for dh in `h_shifts` and the carriers the precursor adduct allows.\nA peak\'s credit is the weight of its cheapest explanation (1 for 0/1 cleavages, `w2` for 2, `w3` for 3),\nand a spectrum\'s score is the credited share of its (weighted) intensity. Defaults follow the forum ablation on a\n241-structure same-formula isomer panel (+0.065 MRR over the common baseline): w2=0.6, linear intensity,\ntol 0.005 Da, H shifts -2..+3, at most 2 cleavages. `BASELINE_CFG` is the common/pv.py-style setting.\n\n    score_molecule(spectra, cand_smiles, cfg=None, cache=None) -> list[float | None]\n\n`spectra`: list of dicts {mz: ndarray, it: ndarray (base peak = 1), adduct: str, prec: float, mode: +1/-1}.\nReturns one score per candidate (mean over the spectra that have peaks; higher = better), None if the SMILES does\nnot parse. Fragment masses are cached per SMILES in `cache` (a dict; pass one in to reuse it across molecules).\nThe enumeration is numba-compiled when numba is importable (pure-Python fallback otherwise, ~100x slower).\n"""\nfrom __future__ import annotations\n\nimport numpy as np\n\n# monoisotopic masses (same values as pv.AMU); other elements come from RDKit\'s periodic table\nAMU = {\'C\': 12.0, \'H\': 1.00782503207, \'N\': 14.0030740048, \'O\': 15.9949146196, \'P\': 30.97376163,\n       \'S\': 31.97207100, \'F\': 18.99840322, \'Cl\': 34.96885268, \'Br\': 78.9183371, \'I\': 126.904473,\n       \'Na\': 22.9897692809, \'K\': 38.96370668, \'Si\': 27.9769265325, \'B\': 11.0093054, \'Se\': 79.9165213}\nH = AMU[\'H\']\nE = 0.00054857990\nPROTON = H - E\nH2O = 2 * H + AMU[\'O\']\nNH4 = AMU[\'N\'] + 4 * H\nFORMATE = AMU[\'C\'] + 2 * H + 2 * AMU[\'O\']\n\n# charge carriers a fragment ion may keep, per precursor adduct (added to the neutral fragment mass)\nCARRIERS = {\n    \'[M+H]+\': (PROTON,), \'[M-H2O+H]+\': (PROTON,), \'[M-2H2O+H]+\': (PROTON,),\n    \'[M+NH4]+\': (PROTON, NH4 - E), \'[M+Na]+\': (PROTON, AMU[\'Na\'] - E), \'[M+K]+\': (PROTON, AMU[\'K\'] - E),\n    \'[M-H]-\': (-PROTON,), \'[M-H2O-H]-\': (-PROTON,), \'[M+CH2O2-H]-\': (-PROTON, FORMATE - PROTON),\n    \'[M+Cl]-\': (-PROTON, AMU[\'Cl\'] + E),\n}\n\nDEFAULT_CFG = dict(\n    w1=1.0,                      # credit for a peak explained by the precursor or a 1-bond cleavage\n    w2=0.6,                      # credit for a peak only explained by a 2-bond cleavage\n    w3=0.3,                      # credit for 3-bond cleavages (only used when max_breaks=3)\n    intensity=\'linear\',          # \'linear\' | \'sqrt\' | a float power applied to `it`\n    mz_power=0.0,                # extra peak weight (mz / prec) ** mz_power (0 = off)\n    tol=0.005,                   # absolute m/z tolerance, Da\n    h_shifts=tuple(range(-2, 4)),  # hydrogen shifts dh applied to neutral fragments (-2..+3)\n    max_breaks=2,                # bond cleavages per fragment (1..3)\n    max_bonds_2=100,             # above this many bonds only 1-bond cleavages are enumerated (cost cap)\n    max_bonds_3=40,              # above this many bonds 3-bond cleavages are skipped\n)\n# the common baseline (pv.py-style): all cleavages equal, sqrt intensity, 0.01 Da, H shifts -2..+2\nBASELINE_CFG = dict(DEFAULT_CFG, w2=1.0, intensity=\'sqrt\', tol=0.01, h_shifts=tuple(range(-2, 3)))\n\n\ndef resolve_cfg(cfg=None):\n    """DEFAULT_CFG updated with `cfg` (unknown keys raise, so typos in variants do not pass silently)."""\n    out = dict(DEFAULT_CFG)\n    for k, v in (cfg or {}).items():\n        if k not in out:\n            raise KeyError(f\'frag_rescore: unknown cfg key {k!r}\')\n        out[k] = v\n    out[\'h_shifts\'] = tuple(int(d) for d in out[\'h_shifts\'])\n    if not 1 <= int(out[\'max_breaks\']) <= 3:\n        raise ValueError(\'frag_rescore: max_breaks must be 1, 2 or 3\')\n    return out\n\n\n# ---------------------------------------------------------------------------------------------------------------\n# fragment enumeration (numba kernel with a pure-Python fallback: same source)\n# ---------------------------------------------------------------------------------------------------------------\ndef _find(parent, a):\n    while parent[a] != a:\n        parent[a] = parent[parent[a]]\n        a = parent[a]\n    return a\n\n\ndef _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, k):\n    """Union the kept bonds; if the graph splits, append each piece\'s mass with cleavage count k."""\n    for a in range(n):\n        parent[a] = a\n        acc[a] = 0.0\n    ncomp = n\n    for e in range(ea.shape[0]):\n        if removed[e]:\n            continue\n        ra = _find(parent, ea[e])\n        rb = _find(parent, eb[e])\n        if ra != rb:\n            parent[ra] = rb\n            ncomp -= 1\n    if ncomp < 2:\n        return cnt\n    for a in range(n):\n        r = _find(parent, a)\n        acc[r] += w[a]\n    for a in range(n):\n        if parent[a] == a:\n            out_m[cnt] = acc[a]\n            out_k[cnt] = k\n            cnt += 1\n    return cnt\n\n\ndef _enumerate(n, w, ea, eb, max_breaks, base_components):\n    """All piece masses after removing 1..max_breaks bonds (k = number removed); row 0.. are the intact pieces."""\n    nb = ea.shape[0]\n    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0\n    n3 = nb * (nb - 1) * (nb - 2) // 6 if max_breaks >= 3 else 0\n    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2 + (base_components + 3) * n3\n    out_m = np.empty(cap, np.float64)\n    out_k = np.empty(cap, np.int8)\n    parent = np.empty(n, np.int64)\n    acc = np.empty(n, np.float64)\n    removed = np.zeros(nb, np.bool_)\n    cnt = 0\n    for i in range(nb):\n        removed[i] = True\n        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)\n        if max_breaks >= 2:\n            for j in range(i + 1, nb):\n                removed[j] = True\n                cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2)\n                if max_breaks >= 3:\n                    for l in range(j + 1, nb):\n                        removed[l] = True\n                        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 3)\n                        removed[l] = False\n                removed[j] = False\n        removed[i] = False\n    return out_m[:cnt], out_k[:cnt]\n\n\ntry:  # numba is on the Kaggle image and in requirements.txt; NUMBA_CACHE_DIR is set by nb/01_setup.py\n    from numba import njit\n    _find = njit(cache=True, nogil=True)(_find)\n    _emit_components = njit(cache=True, nogil=True)(_emit_components)\n    _enumerate = njit(cache=True, nogil=True)(_enumerate)\n    HAVE_NUMBA = True\nexcept Exception:  # pragma: no cover - fallback path\n    HAVE_NUMBA = False\n\n\ndef mol_graph(smi):\n    """(atom masses incl. implicit H, bond begin idx, bond end idx, n connected pieces) or None if unparsable."""\n    from rdkit import Chem, RDLogger\n    RDLogger.DisableLog(\'rdApp.*\')\n    try:\n        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None\n    except Exception:\n        m = None\n    if m is None or m.GetNumAtoms() == 0:\n        return None\n    pt = Chem.GetPeriodicTable()\n    w = np.empty(m.GetNumAtoms(), np.float64)\n    for a in m.GetAtoms():\n        s = a.GetSymbol()\n        am = AMU.get(s)\n        if am is None:\n            am = pt.GetMostCommonIsotopeMass(s)\n        w[a.GetIdx()] = am + a.GetTotalNumHs() * H\n    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)\n    eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)\n    return w, ea, eb, len(Chem.GetMolFrags(m))\n\n\ndef fragment_levels(smi, max_breaks=2, max_bonds_2=100, max_bonds_3=40):\n    """Sorted neutral fragment masses grouped by the fewest cleavages that produce them: [k=0, k=1, ..., k=max].\n\n    k=0 holds the intact molecule (sum of its pieces, and each piece if the SMILES has several). None if the\n    SMILES does not parse.\n    """\n    g = mol_graph(smi)\n    if g is None:\n        return None\n    w, ea, eb, npieces = g\n    nb = len(ea)\n    mb = int(max_breaks)\n    if mb >= 3 and nb > max_bonds_3:\n        mb = 2\n    if mb >= 2 and nb > max_bonds_2:\n        mb = 1\n    levels = [np.array([w.sum()])]\n    if npieces > 1:  # salts / mixtures: each intact piece also counts as uncleaved\n        from rdkit import Chem\n        m = Chem.MolFromSmiles(smi)\n        levels = [np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in Chem.GetMolFrags(m)]]))]\n    if nb == 0:\n        return levels + [np.zeros(0) for _ in range(int(max_breaks))]\n    fm, fk = _enumerate(len(w), w, ea, eb, mb, npieces)\n    fm = np.concatenate([levels[0], fm])\n    fk = np.concatenate([np.zeros(len(levels[0]), np.int8), fk])\n    key = np.round(fm, 5)\n    order = np.lexsort((fk, key))                  # by mass, then fewest cleavages first\n    key, fm, fk = key[order], fm[order], fk[order]\n    first = np.ones(len(key), bool)\n    first[1:] = key[1:] != key[:-1]\n    fm, fk = fm[first], fk[first]\n    return [np.sort(fm[fk == k]) for k in range(int(max_breaks) + 1)]\n\n\n# ---------------------------------------------------------------------------------------------------------------\n# scoring\n# ---------------------------------------------------------------------------------------------------------------\ndef _carriers(adduct, mode):\n    c = CARRIERS.get(adduct)\n    if c is not None:\n        return c\n    if isinstance(adduct, str) and adduct.endswith(\'-\'):\n        return (-PROTON,)\n    if isinstance(adduct, str) and adduct.endswith(\'+\'):\n        return (PROTON,)\n    return (PROTON,) if (mode or 1) > 0 else (-PROTON,)\n\n\ndef _prep_spectrum(s, c):\n    """Peak weights and the neutral masses each peak would correspond to, for every (carrier, dh) pair."""\n    mz = np.asarray(s.get(\'mz\', ()), np.float64).ravel()\n    it = np.asarray(s.get(\'it\', ()), np.float64).ravel()\n    n = min(len(mz), len(it))\n    mz, it = mz[:n], it[:n]\n    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)\n    mz, it = mz[ok], it[ok]\n    if len(mz) == 0:\n        return None\n    p = c[\'intensity\']\n    iw = it if p == \'linear\' else np.sqrt(it) if p == \'sqrt\' else it ** float(p)\n    if c[\'mz_power\']:\n        prec = float(s.get(\'prec\') or mz.max())\n        iw = iw * (mz / prec) ** float(c[\'mz_power\'])\n    tot = iw.sum()\n    if not tot > 0:\n        return None\n    shifts = np.array([car + dh * H for car in _carriers(s.get(\'adduct\'), s.get(\'mode\')) for dh in c[\'h_shifts\']])\n    q = (mz[None, :] - shifts[:, None]).ravel()  # neutral mass needed, per (shift, peak)\n    return iw / tot, q, len(shifts), len(mz)\n\n\ndef _score_spectrum(levels, weights, prep, tol):\n    iw, q, ns, npk = prep\n    best = np.zeros(npk)\n    for arr, wt in zip(levels, weights):\n        if len(arr) == 0 or wt <= 0:\n            continue\n        a = np.searchsorted(arr, q - tol, \'left\')\n        b = np.searchsorted(arr, q + tol, \'right\')\n        hit = (b > a).reshape(ns, npk).any(axis=0)\n        best = np.where(hit & (wt > best), wt, best)\n    return float(iw @ best)\n\n\ndef candidate_levels(smi, cfg=None, cache=None):\n    """Cached fragment_levels for one SMILES under `cfg` (only the enumeration keys matter)."""\n    return _levels_cached(smi, resolve_cfg(cfg), cache)\n\n\ndef _levels_cached(smi, c, cache):\n    key = (smi, int(c[\'max_breaks\']), int(c[\'max_bonds_2\']), int(c[\'max_bonds_3\']))\n    if cache is not None and key in cache:\n        return cache[key]\n    try:\n        lv = fragment_levels(smi, c[\'max_breaks\'], c[\'max_bonds_2\'], c[\'max_bonds_3\'])\n    except Exception:\n        lv = None\n    if cache is not None:\n        cache[key] = lv\n    return lv\n\n\ndef score_molecule(spectra, cand_smiles, cfg=None, cache=None):\n    """One score per candidate: mean explained-intensity share over the molecule\'s spectra (None: unparsable)."""\n    c = resolve_cfg(cfg)\n    cache = {} if cache is None else cache\n    weights = [1.0, float(c[\'w1\']), float(c[\'w2\']), float(c[\'w3\'])][: int(c[\'max_breaks\']) + 1]\n    preps = [p for p in (_prep_spectrum(s, c) for s in (spectra or [])) if p is not None]\n    tol = float(c[\'tol\'])\n    out = []\n    for smi in cand_smiles:\n        lv = _levels_cached(smi, c, cache)\n        if lv is None:\n            out.append(None)\n            continue\n        if not preps:\n            out.append(0.0)\n            continue\n        out.append(float(np.mean([_score_spectrum(lv, weights, p, tol) for p in preps])))\n    return out\n\n\ndef warmup():\n    """Compile the numba kernel once (a few seconds) so the first real molecule is not charged for it."""\n    fragment_levels(\'CCOC(=O)c1ccccc1O\')\n    return HAVE_NUMBA\n',encoding="utf-8")
"""CPU analog fitting and paired retrieval evaluation."""
from functools import lru_cache


def analog_cv(records, keys, identity, spectra_cache, hold_canonical):
    import hashlib
    import lightgbm as lgb
    import pyarrow as pa
    import pyarrow.parquet as pq
    from sklearn.model_selection import GroupKFold
    import analog_core as core

    columns = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct',
               'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    source = pq.ParquetFile(TRAIN)
    clean = WORK / 'analog_train_clean.parquet'
    canonical = lru_cache(maxsize=None)(lambda sm: identity(sm)[0] if isinstance(sm, str) else None)
    schema = pa.schema([source.schema_arrow.field(c) for c in columns])
    with pq.ParquetWriter(clean, schema) as writer:
        for batch in source.iter_batches(columns=columns, batch_size=32768):
            frame = batch.to_pandas()
            ck = frame.normalized_smiles.map(canonical)
            ok = ck.notna() & ~ck.isin(hold_canonical) & ~frame.inchikey14.isin(HOLDOUT)
            frame = frame.loc[ok].copy()
            frame['inchikey14'] = ck[ok]
            writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
    lib = core.library_from_parquet(str(clean), skip_libs=())
    clean.unlink()
    overlap = set(lib.structs.ik14) & hold_canonical
    if overlap:
        raise ValueError(f'analog library contains held-out identities: {sorted(overlap)[:8]}')
    features = list(core.FEATS)
    if len(features) != 15 or features[-1] != 'atoms':
        raise ValueError(f'Expected exact 15 CC0 features, got {features}')
    print(f'M54_ANALOG15|INDEX|n_structures={len(lib.structs)}|holdout_overlap=0|features={",".join(features)}',flush=True)

    inverse_adduct = {i: ad for ad, i in lib.add_codes.items()}
    row_groups = {}
    for i, structure in enumerate(lib.struct):
        slots = row_groups.setdefault(int(structure), [])
        if len(slots) < core.MAX_QUERY_SPECTRA:
            slots.append(i)

    def train_specs(i):
        return [(inverse_adduct[lib.adduct[r]], lib.prec[r], *lib.peaks(r)) for r in row_groups[i]]

    def eval_specs(obs):
        result = []
        for s in obs:
            mz, it = core.top_peaks(s['mz'], s['it'], s['prec'])
            if len(mz) >= 3:
                result.append((s['adduct'], s['prec'], mz, it))
        return result

    def generate(specs, excluded=frozenset()):
        direct, _ = core.direct_match(lib, specs, exclude_struct=excluded)
        near = core.neighbours(lib, specs, exclude_struct=excluded)
        cands = core.generate_candidates(lib, near)
        if cands.empty:
            return direct, None
        return direct, core.features(cands, specs)

    groups = lib.structs.ik14.to_numpy()
    positions = np.arange(len(groups))
    folds = list(GroupKFold(5).split(positions, groups=groups))
    print(f"M54_ANALOG15|TRAIN_SPECS_PASS|n={len(train_specs(0))}",flush=True)
    parts = []
    for fold, (_, val) in enumerate(folds):
        excluded = frozenset(map(int, val))
        rows = []
        for i in val:
            _, candidates = generate(train_specs(i), excluded)
            if candidates is not None:
                candidates['target'] = (candidates.ik14 == groups[i]).astype(int)
                candidates['query'] = i
                candidates['fold'] = fold
                rows.append(candidates[['query','fold','target',*features]])
        if not rows:
            raise ValueError(f'Fold {fold} generated no candidate rows')
        parts.append(pd.concat(rows, ignore_index=True))
        print(f'M54_ANALOG15|FEATURE_FOLD|fold={fold}|query_count={len(val)}|candidate_rows={len(parts[-1])}',flush=True)
    table = pd.concat(parts, ignore_index=True)

    def fit(frame):
        frame = frame.sort_values('query', kind='stable')
        if frame.target.nunique() != 2:
            raise ValueError('LightGBM requires positive and negative candidates')
        ranker = lgb.LGBMRanker(max_depth=4, num_leaves=15, min_child_samples=40,
                              reg_lambda=5., n_estimators=120, random_state=54,
                              verbosity=-1, n_jobs=4)
        ranker.fit(frame[features], frame.target, group=frame.groupby('query',sort=False).size())
        return ranker

    oof = np.full(len(table), np.nan)
    for fold in range(5):
        mask = table.fold == fold
        oof[mask] = fit(table[~mask]).predict(table.loc[mask,features])
    if not np.isfinite(oof).all():
        raise ValueError('Nonfinite out-of-fold LightGBM predictions')
    oof_path = WORK/'analog_ranker_15f_oof.txt'
    full_path = WORK/'analog_ranker_15f_full.txt'
    table.assign(oof_raw=oof)[['query','fold','target','oof_raw']].to_parquet(WORK/'analog_oof_predictions.parquet')
    model = fit(table)
    model.booster_.save_model(str(oof_path))

    def merge(incoming, pred, direct, count):
        if direct >= .80:
            return incoming
        qualifying = {key: score for key, score in pred.items() if score >= -1 and key is not None}
        if count == 0:
            base = {k: 1 / (i + 1) for i,k in enumerate(incoming)}
            return sorted(incoming, key=lambda k: -(base[k] + (
                .5 * (1 + np.clip(qualifying[k], -3, 3) / 3) if k in qualifying else 0)))
        present = set(incoming)
        novel = sorted((k for k in qualifying if k not in present), key=lambda k: -qualifying[k])
        return (novel[:count] + incoming)[:25]

    def predict(specs):
        direct, candidates = generate(eval_specs(specs))
        if candidates is None:
            return direct, {}, {}
        pred = model.predict(candidates[features])
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite holdout LightGBM predictions')
        return direct, dict(zip(candidates.ik14,pred)), dict(zip(candidates.ik14,candidates.smiles))

    by_query = {k: g for k,g in pd.DataFrame(records).groupby('query_id')}
    needed = [('ALL_UNSEEN',set(keys)), ('NP_VT15',set(NP_KEYS)&keys),('NON_NP_100',keys-set(NP_KEYS))]
    if [len(cohort) for _,cohort in needed] != [338,238,100]:
        raise ValueError(f'Unexpected cohort sizes: {[(n,len(ids)) for n,ids in needed]}')
    evaluations = {}
    exported = []
    rank2_inputs = {}
    start = time.monotonic()
    for k in sorted(keys):
        if k not in by_query:
            evaluations[k] = {view: (0.,0.,[0.]*4,[np.nan]*4) for view in range(2)}
            continue
        frame = by_query[k]
        truth = identity(frame.true_smiles.iloc[0])[0]
        real, blind = spectra_cache[k]
        direct, pred, structures = predict(real)
        exported.extend(dict(query_id=k,key=j,smiles=structures[j],score=v,blind=False) for j,v in pred.items())
        bdirect, bpred, structures = predict(blind) if blind else (0.,{},{})
        exported.extend(dict(query_id=k,key=j,smiles=structures[j],score=v,blind=True) for j,v in bpred.items())
        rank2_inputs[k]=(truth,direct,pred,bdirect,bpred,bool(blind),frame)
        result = {}
        for view in range(2):
            slice_frame = frame
            if view:
                vt = frame[frame.in_vt]
                head = frame[frame.in_main & ~frame.in_vt].sort_values('base_rank').head(1)
                slice_frame = pd.concat([vt,head])
            incoming = list(dict.fromkeys(slice_frame.sort_values('base_rank').smiles.map(lambda s: identity(s)[0])))[:25]
            blind_in = list(dict.fromkeys(slice_frame.sort_values('blind_base_neural',ascending=False,kind='stable').smiles.map(lambda s: identity(s)[0])))[:25]
            rr = lambda ranking: 1./(ranking.index(truth)+1) if truth in ranking[:25] else 0.
            result[view] = (rr(incoming),rr(blind_in) if blind else np.nan,
                           [rr(merge(incoming,pred,direct,n)) for n in [0,1,3,5]],
                           [rr(merge(blind_in,bpred,bdirect,n)) if blind else np.nan for n in [0,1,3,5]])
        evaluations[k] = result
    pd.DataFrame(exported,columns=["query_id","key","smiles","score","blind"]).to_parquet(WORK/"analog15_eval_preds.parquet",index=False)
    elapsed = time.monotonic()-start
    rng = np.random.default_rng(54)
    for cohort,ids in needed:
        view=int(cohort=="NP_VT15")
        base, _, real, blind = zip(*(evaluations[k][view] for k in sorted(ids)))
        base, real, blind = np.asarray(base),np.asarray(real),np.asarray(blind)
        boot_rows = rng.integers(len(base),size=(1000,len(base)))
        for i,count in enumerate([0,1,3,5]):
            rr = real[:,i]
            delta = rr-base
            lo, hi = np.quantile(delta[boot_rows].mean(1),[.025,.975])
            bm = np.nanmean(blind[:,i])
            print(f'M54_ANALOG15|cohort={cohort}|n={len(ids)}|k={count}|base_mrr25={base.mean():.6f}'
                  f'|agree_mrr25={real[:,0].mean():.6f}|insert_mrr25={rr.mean():.6f}'
                  f'|recall25_base={(base>0).mean():.6f}|recall25_insert={(rr>0).mean():.6f}'
                  f'|blind_mrr25={bm:.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}'
                  f'|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|secs_per_query={elapsed/len(keys):.4f}',flush=True)


    def select_rank2(blind_mode):
        chosen=[]
        for q,(_,di,pr,bdi,bpr,has,g) in rank2_inputs.items():
            if blind_mode and not has:continue
            di,pr=(bdi,bpr) if blind_mode else (di,pr)
            if di<.80 and pr:
                key,value=max(pr.items(),key=lambda row:row[1])
                if value>=-.5:
                    chosen.append((float(value),q,key))
        chosen.sort(reverse=True)
        return {q:k for _,q,k in chosen[:round(.5*len(chosen))]}
    selected=[select_rank2(False),select_rank2(True)]
    def replay_rank2(q,view,blind_mode):
        if q not in rank2_inputs:return np.nan if blind_mode else 0.
        truth,_,_,_,_,has,g=rank2_inputs[q]
        if blind_mode and not has:return np.nan
        if view:
            vt=g[g.in_vt]
            head=g[g.in_main & ~g.in_vt].sort_values('base_rank').head(1)
            g=pd.concat([vt,head])
        g=g.sort_values('blind_base_neural' if blind_mode else 'base_rank',ascending=not blind_mode,kind='stable')
        old=list(dict.fromkeys(g.smiles.map(lambda sm:identity(sm)[0])))[:25]
        k=selected[int(blind_mode)].get(q)
        if old and k is not None and k not in old[:2]:
            old=(old[:1]+[k]+[j for j in old[1:] if j!=k])[:25]
        return 1/(old.index(truth)+1) if truth in old else 0.
    for cohort,ids in needed:
        view=int(cohort=='NP_VT15')
        ids=sorted(ids)
        base=np.array([evaluations[q][view][0] for q in ids])
        real=np.array([replay_rank2(q,view,False) for q in ids])
        blind=np.array([replay_rank2(q,view,True) for q in ids])
        delta=real-base
        lo,hi=np.quantile(delta[rng.integers(len(ids),size=(1000,len(ids)))].mean(1),[.025,.975])
        print(f'M54_ANALOG15|cohort={cohort}|arm=guarded_rank2|n={len(ids)}|base_mrr25={base.mean():.6f}|insert_mrr25={real.mean():.6f}|recall25_base={(base>0).mean():.6f}|recall25_insert={(real>0).mean():.6f}|blind_n={np.isfinite(blind).sum()}|blind_mrr25={np.nanmean(blind):.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}',flush=True)

    # Refit on leave-one-molecule-out features from the same clean training population.
    full_parts = []
    for i in positions:
        _, candidates = generate(train_specs(i),frozenset([int(i)]))
        if candidates is not None:
            candidates['target'] = (candidates.ik14==groups[i]).astype(int)
            candidates['query'] = i
            full_parts.append(candidates[['query','target',*features]])
    fit(pd.concat(full_parts,ignore_index=True)).booster_.save_model(str(full_path))
    manifest = dict(features=features,holdout_overlap=0,training_structures=len(groups),
                    insertion_threshold=-1,refit_scope='all eligible non-holdout competition structures',files={})
    for p in (oof_path,full_path,WORK/"analog15_eval_preds.parquet",WORK/'analog_oof_predictions.parquet'):
        with p.open('rb') as stream:
            manifest['files'][p.name] = dict(sha256=hashlib.file_digest(stream,'sha256').hexdigest(),bytes=p.stat().st_size)
    (WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))

from rdkit.Chem.MolStandardize import rdMolStandardize
WORK=Path('/kaggle/working')
TRAIN=one('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=120000)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return (Chem.MolToInchiKey(taut.Canonicalize(m))[:14],) if m is not None else (None,)
h=pd.read_parquet(TRAIN,columns=['normalized_smiles'],filters=[('inchikey14','in',HOLDOUT)])
hold=set(HOLDOUT)|{identity(s)[0] for s in h.normalized_smiles.dropna().unique()}
spectra={}
for q,g in f.groupby('query_id'):
    s=g.iloc[0]; sign=1 if s.fragment_sign>0 else -1
    ad='[M+H]+' if sign>0 else '[M-H]-'
    real=dict(adduct=ad,prec=float(s.precursor_mz),mz=s.mz,it=s.intensity)
    blind=[dict(adduct=ad,prec=float(s.blind_donor_mass)+sign*1.007276,mz=s.blind_mz,it=s.blind_intensity)] if q in paired else []
    spectra[q]=([real],blind)
install_analog_sources()
analog_cv(f.to_dict('records'),set(COHORT_KEYS),identity,spectra,hold)

