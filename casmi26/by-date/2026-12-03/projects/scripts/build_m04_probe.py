import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
base = (HERE / "m02_probe.py").read_text(encoding="utf-8")
prefix = base[:base.index("\nvt = ")].replace("import torch\n", "")
mode = base[base.index("\ndef mode("):base.index("\ndef collate_groups(")]
lib = base[base.index("\nPROTON ="):base.index("\nreport = []", base.index("\ndef build_index("))]
bounds = base[base.index("\ndef bounds("):base.index("\n\ncandidate_sets")]
code = prefix + "\n" + (HERE / "m04_panel.py").read_text(encoding="utf-8") + bounds + mode + lib + '''

def evaluate(cross, k_values):
    masses, index = build_index(int(cross), cross)
    outcomes = {k: [] for k in k_values}
    for truth, spectra in groups.items():
        best = {k: (0., '') for k in k_values}
        for q in spectra:
            direction = mode(q.ionization_mode)
            if cross and q.adduct not in ADDUCT:
                continue
            center = q.precursor_mz - (ADDUCT[q.adduct] if cross else 0.)
            if not np.isfinite(center):
                continue
            lo, hi = bounds(center, center*(12e-6 if cross else 10e-6) + .002, masses)
            qpeaks = peaks(q.ms2_mzs, q.ms2_normalized_intensities)
            for _, _, ion, adduct, smi, reader, row in index[lo:hi]:
                if ion != direction:
                    continue
                score, count = cosine(qpeaks, ref_peaks(reader, row))
                improved = [k for k in k_values if count >= k and score > best[k][0]]
                if not improved:
                    continue
                ident, exact = identity(smi)
                if ident and (not cross or abs(exact - center) <= center * 15e-6):
                    for k in improved:
                        best[k] = score, ident
        for k in k_values:
            outcomes[k].append((truth, *best[k]))
    return outcomes


strict = evaluate(False, (4,))
cross = evaluate(True, (3, 4))
report = []
for name, values, threshold in (
    ('Strict precursor K4 .80', strict[4], .80),
    ('Cross NM K4 .80', cross[4], .80),
    ('Cross NM K4 .78', cross[4], .78),
    ('Cross NM K3 .80', cross[3], .80),
):
    row = {'arm': name, 'n': len(values)}
    for tier, lo, hi in (('T1', threshold, 1.01), ('T2', .72, threshold)):
        correct = sum(t == g for t, s, g in values if lo <= s < hi)
        wrong = sum(t != g for t, s, g in values if lo <= s < hi)
        row[tier + '_correct'] = correct
        row[tier + '_wrong'] = wrong
        row[tier + '_net'] = correct - wrong
    report.append(row)
table('Probe 2 | Exact library sweep', report)
print(f'M04 wall time {time.monotonic()-START:.1f}s', flush=True)
'''
ast.parse(code)
meta = {
    "id": "krishnaanchal/casmi26-m04-probe", "title": "CASMI26 M04 Probe", "code_file": "notebook.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
    "enable_internet": False, "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "dataset_sources": [
        "metric/rdkit-2026-3-3-wheel", "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets", "taeyangg4/casmi26-extlib-gnps-full",
        "samartalwar/casmi-2026-spectral-library-massbankharmonized", "nakhun/casmi26-extlib2",
        "qwertykeypadapple/casmi26-lotus-candidates",
    ],
}
dst = ROOT / "m04_probe"
dst.mkdir(exist_ok=True)
notebook = dict(nbformat=4, nbformat_minor=4,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, cells=[
    dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code),
])
(dst / "notebook.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
