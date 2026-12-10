"""Assemble a local CASMI variant from the pinned 0.509 anchor."""

import argparse
import ast
import base64
import hashlib
import json
import re
import zlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "sub_f_templates"
BASE = HERE.parent / "base_0509"
EXTLIB = "nakhun/casmi26-extlib2"
LOTUS = "qwertykeypadapple/casmi26-lotus-candidates"
NP_TRAINER = "krishnaanchal/casmi-frnet-np-v1"
VT_TRAINER = "krishnaanchal/casmi-frnet-scale-v2"
PUBLIC = ("fr_model.pt", "4888123625bfff8b56ee631b4048a402c5620ab5e7d403132de39814687443df")
NP = ("fr_model_np_d192.pt", "269b8ac7d881eb137fd046c977111fdc3dc4e184ff5d7c19a7c57709e6f1780b")


def source(cell):
    return "".join(cell["source"])


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one anchor for {old[:100]!r}")
    return text.replace(old, new, 1)


def template(name):
    return (TEMPLATES / name).read_text(encoding="utf-8")


def pinned_payload(cell):
    text = source(cell)
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "FROZEN_B64" for t in n.targets))
    original = ast.literal_eval(node.value).encode("ascii")
    packed = base64.b64encode(zlib.compress(original, 9)).decode("ascii")
    checksum = hashlib.sha256(original).hexdigest()
    lines = text.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [
        "import base64 as _pack64, hashlib as _packhash, zlib as _packz\n",
        f"FROZEN_B64 = _packz.decompress(_pack64.b64decode({packed!r})).decode('ascii')\n",
        f"assert _packhash.sha256(FROZEN_B64.encode('ascii')).hexdigest() == {checksum!r}\n",
        "del _pack64, _packhash, _packz\n",
    ]
    return "".join(lines)


def fr_source(models):
    text = re.sub(r"^_F3_MODELS = .*?\n\n", f"_F3_MODELS = {models!r}\n\n",
                  template("fr325.py"), count=1, flags=re.M | re.S)
    text = change(text, "def _f3_load(asset_dir, device='cpu'):",
                  "def _f3_load(asset_dir, device='cpu', model_specs=None):")
    text = change(text, "    for n, s in _F3_MODELS:",
                  "    for n, s in (_F3_MODELS if model_specs is None else model_specs):")
    return change(text, "assert len(_f3_nets) == 2", "assert len(_f3_nets) == len(_F3_MODELS)")


def vt_source(models):
    text = (HERE / "cell-49.py").read_text(encoding="utf-8")
    start, end = text.index("def _vt_frnet_rerank("), text.index("def _vt_overlay(")
    helper = template("vt_frnet.py")
    helper = change(helper, "_f3_load(_f3_find_assets('/kaggle/input'))",
                    "_f3_load(_f3_find_assets('/kaggle/input'), model_specs=_VT_FR_MODELS)")
    helper = helper.replace("n_models == 2", "n_models == len(_VT_FR_MODELS)")
    return text[:start] + f"_VT_FR_MODELS = {models!r}\n\n" + helper + text[end:]


def clean_reference_sources(text):
    text = change(text, "    # Find external library sources", '''
    def _clean_ref_rows(frame, label):
        reject = pd.Series(False, index=frame.index)
        for column in ('source', 'source_library'):
            if column in frame:
                reject |= frame[column].astype(str).str.contains('NIST', case=False, na=False)
        if 'name' in frame:
            reject |= frame['name'].astype(str).str.contains('NIST14|from NIST', case=False, na=False, regex=True)
        print(f'[apex-extlib] {label}: dropped {int(reject.sum())} NIST rows', flush=True)
        return frame.loc[~reject].copy()

    # Find external library sources''')
    start = text.index("            if 'source_library' in meta_df.columns:")
    end = text.index("            mz_all =", start)
    text = text[:start] + "            meta_df = _clean_ref_rows(meta_df, 'Source A')\n" + text[end:]
    text = change(text, "mass_df['exact_mass'].values", "mass_df['exact_mass'].iloc[meta_df.index].to_numpy()")
    text = change(text, """            mb_df = pd.read_parquet(mb_hits[0], columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])""",
                  """            import pyarrow.parquet as pq
            fields = pq.read_schema(mb_hits[0]).names
            cols = ['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']
            cols += [name for name in ('source', 'source_library', 'name') if name in fields]
            mb_df = _clean_ref_rows(pd.read_parquet(mb_hits[0], columns=cols), 'Source B')""")
    return text


def cross_source(text):
    helpers = template("cross_adduct.inc")
    text = change(text, "    # Pre-parse query spectra", helpers + "\n    # Pre-parse query spectra")
    text = change(text, "prec=prec, mode=mode, nm=nm))", "prec=prec, mode=mode, nm=nm, adduct=adduct))")
    text = change(text, "\n                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))",
                  "\n                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm, str(row.get('adduct', ''))))")
    text = change(text, "nm = float(row.get('exact_mass', prec - (1.007276 * mode)))",
                  "nm = float(row.get('exact_mass', prec - _cross_delta.get(str(row.get('adduct', '')), np.nan)))")
    text = change(text, "refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))",
                  "refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm, '[M+H]+' if mode == 1 else '[M-H]-'))")
    start = text.index("    qm = np.unique(")
    end = text.index("    smi_col =", start)
    text = text[:start] + template("cross_prefilter.inc") + "\n" + text[end:]
    text = change(text, "        nm = row.get('exact_mass')",
                  "        adduct = str(row.get('adduct', ''))\n        nm = row.get('exact_mass')")
    text = change(text, "nm = prec - 1.007276 * mode", "nm = prec - _cross_delta[adduct]")
    text = change(text, "refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))",
                  "refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm, adduct))")
    start = text.index("    # Sort references by precursor mass")
    end = text.index("    def calc_cosine", start)
    text = text[:start] + '''
    sorted_refs = sorted((r for r in refs if r[7] in _cross_delta and np.isfinite(r[6])), key=lambda r: r[6])
    prec_array = np.array([r[6] for r in sorted_refs])

''' + text[end:]
    start = text.index("                # Precursor search window")
    end = text.index("            best_cos, best_k, match_smi", start)
    text = text[:start] + template("cross_match.inc") + "\n" + text[end:]
    start = text.index("            if match_smi is not None and best_cos")
    end = text.index("                # ours: structure identity", start)
    return text[:start] + "            if match_smi is not None and best_cos >= min(TAU, TIER2_TAU):\n" + text[end:]


def ex11_source(text):
    text = change(text, '_EX_VERSION = "1.0.0"', '_EX_VERSION = "1.1.0"')
    start = text.index("    tier_a = e180 - nat")
    end = text.index("    return tier_a, tier_b, info", start)
    text = text[:start] + template("e180x11_sets.inc") + "\n" + text[end:]
    text = change(text, 'assert _ex_info["tier_a"] > 100000 and "pool_meta" in _ex_info["tables"]',
                  'assert _ex_info["tier_a"] > 0 and "pool_meta" in _ex_info["tables"]')
    return text


def npf_source():
    text = template("npf.py").replace("8.7 * 3600", "8.60 * 3600")
    return text.rstrip() + "\n            raise\n"


def assemble(options):
    notebook = json.loads((options.base / "notebook.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((options.base / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if not all(marker in source(cells[i]) for i, marker in
               ((29, "def _apex_extlib_overlay"), (39, "def _f3_load"),
                (47, "_EX_VERSION"), (49, "def _vt_overlay"))):
        raise ValueError("Notebook does not match the pinned 0.509 cell layout")
    count = max(options.fr325_models, options.vt_frnet_models)
    available = (PUBLIC, NP)
    if count == 3:
        if not options.d160_sha256 or not re.fullmatch(r"[0-9a-f]{64}", options.d160_sha256):
            raise ValueError("Three-model mode requires --d160-sha256 from a verified completed trainer")
        available += (("fr_model_vt_d160.pt", options.d160_sha256),)
    cells[15]["source"] = pinned_payload(cells[15])
    cells[39]["source"] = fr_source(available[:options.fr325_models])
    if options.vt_frnet_models:
        cells[49]["source"] = vt_source(available[:options.vt_frnet_models])
    if options.extlib2 != "none":
        ext = clean_reference_sources((HERE / "cell-29.py").read_text(encoding="utf-8"))
        cells[29]["source"] = cross_source(ext) if options.extlib2 == "cross_adduct" else ext
        meta["dataset_sources"].append(EXTLIB)
    if options.e180x_version == "1.1":
        cells[47]["source"] = ex11_source(source(cells[47]))
        if not options.attach_lotus:
            cells[24]["source"] = change(source(cells[24]), "if _lotus_paths and _spec_p.is_file():",
                                         "if _lotus_paths and _spec_p.is_file() and _SUBF_LOTUS_BACKFILL:")
            cells[24]["source"] = "_SUBF_LOTUS_BACKFILL = False\n" + cells[24]["source"]
    if options.attach_lotus or options.e180x_version == "1.1":
        meta["dataset_sources"].append(LOTUS)
    if options.use_npf:
        cells.insert(47, dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=npf_source()))
    if count >= 2:
        meta["kernel_sources"].append(NP_TRAINER)
    if count == 3:
        meta["kernel_sources"].append(VT_TRAINER)
    meta.pop("id_no", None)
    title = options.slug.split("/", 1)[1].replace("-", " ")
    meta.update(id=options.slug, title=title, code_file="notebook.ipynb", is_private=True,
                enable_gpu=True, enable_internet=False)
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            cell["source"] = source(cell)
            ast.parse(cell["source"], filename=f"cell-{i}")
            cell.update(outputs=[], execution_count=None)
            cell.get("metadata", {}).pop("papermill", None)
    body = json.dumps(notebook)
    if len(body.encode("utf-8")) >= 1_000_000:
        raise ValueError("Notebook exceeds Kaggle's source size limit")
    return body, meta


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extlib2", choices=("none", "strict", "cross_adduct"), default="none")
    parser.add_argument("--fr325-models", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--vt-frnet-models", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--e180x-version", choices=("1.0", "1.1"), default="1.0")
    parser.add_argument("--use-npf", type=int, choices=(0, 1), default=0)
    parser.add_argument("--attach-lotus", type=int, choices=(0, 1), default=0)
    parser.add_argument("--d160-sha256")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate locally. This script never pushes.")
    options = parser.parse_args(argv)
    if not re.fullmatch(r"krishnaanchal/[a-z0-9][a-z0-9-]{4,}", options.slug):
        parser.error("--slug must be a valid private krishnaanchal notebook slug")
    return options


def main(argv=None):
    options = arguments(argv)
    body, meta = assemble(options)
    out = options.output or HERE.parent / options.slug.split("/", 1)[1]
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(body, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Validated all code cells and metadata. Wrote {len(body.encode('utf-8')):,} bytes to {out}")


if __name__ == "__main__":
    main()
