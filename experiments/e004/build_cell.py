"""Rebuild the overlay cell from the archived E002 source with exact edits."""
from pathlib import Path

ROOT = Path(__file__).parent
source = (ROOT / "baseline_overlay.py").read_text()


def replace_once(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace_once("mode=mode, nm=nm)", "mode=mode, nm=nm, adduct=adduct)")
replace_once("key, smi, nm))", "key, smi, nm, 'GNPS'))")
replace_once("'', smi, nm))", "'', smi, nm, 'MassBank'))")
replace_once("    hits_count = 0", "    e004_records = []\n    hits_count = 0")
replace_once("            best_match = (0.0, 0, None)", "            winner_scan, winner_ref = None, None\n            best_match = (0.0, 0, None)")
replace_once("                        best_match = (cos, n_matched, ref[5])", "                        best_match = (cos, n_matched, ref[5])\n                        winner_scan, winner_ref = q, ref")
replace_once("                hits_count += 1", """                hits_count += 1
                veto, detail = decision(match_smi, q_list, winner_scan,
                                        enabled=globals().get('E004_ENABLED', True))
                detail.update(molecule_id=mid, source=winner_ref[7],
                              cosine=best_cos, matched_peaks=best_k,
                              winning_adduct=winner_scan['adduct'],
                              winning_precursor=winner_scan['prec'],
                              reference_precursor=winner_ref[1],
                              before=smis,
                              baseline_after=([match_smi] + [s for s in smis if s != match_smi])[:25])
                e004_records.append(detail)
                if veto:
                    new_smiles_list.append(smiles_str)
                    continue""")
replace_once("    res_df = sub.copy()", """    e004_audit = dict(version=VERSION, enabled=globals().get('E004_ENABLED', True),
                      pipeline_done=bool(globals().get('PIPELINE_DONE')),
                      adduct_counts=te['adduct'].astype(str).value_counts().to_dict(),
                      molecules=len(sub), records=e004_records,
                      vetoes=sum(r['veto'] for r in e004_records))
    with open(os.path.join(work, 'e004_audit.json'), 'w') as handle:
        json.dump(e004_audit, handle, indent=2)
    res_df = sub.copy()""")
helper = (ROOT / "mass_guard.py").read_text()
(ROOT / "overlay_cell.py").write_text(helper + '\n\n' + source)
compile(helper + '\n\n' + source, 'overlay_cell.py', 'exec')
