def replay_local_stages(frame, rows, records, root):
    """Fill stages reproducible from the candidate export and incoming order traces."""
    if records.get(ARMS[1]) and (records.get(ARMS[2]) or records.get(ARMS[3])):
        wheel = require_one(root,'rdkit-2026.3.3-*cp313*.whl')
        if digest(wheel) != '9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3':
            raise ValueError('RDKit wheel pin mismatch')
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheel)],check=True,timeout=90)
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdMolDescriptors
        if rdBase.rdkitVersion!='2026.03.3':
            raise ValueError(f'Unexpected RDKit version {rdBase.rdkitVersion}')

        for q,g in frame.groupby('query_id',sort=False):
            row=rows[q]
            by_key={str(r.key):r for r in g.itertuples(index=False)}
            query=g.iloc[0]
            out_nlc={}; out_formula={}
            for mode in ('real','blind'):
                incoming=row['orders'][ARMS[1]].get(mode)
                if incoming is None:
                    out_nlc[mode]=out_formula[mode]=None
                    continue
                if any(k not in by_key for k in incoming):
                    raise ValueError(f'{q}: NLC/Formula input missing from candidate export')
                sm=[by_key[k].smiles for k in incoming]
                masses=query['mz' if mode=='real' else 'blind_mz']
                intensity=query['intensity' if mode=='real' else 'blind_intensity']
                neutral=float(query['neutral_mass' if mode=='real' else 'blind_donor_mass'])
                sign=1 if query.fragment_sign>0 else -1
                prec=float(query.precursor_mz) if mode=='real' else neutral+sign*1.007276
                direct=float(query['direct_lib_sim' if mode=='real' else 'blind_direct_lib_sim'])
                obs=pd.DataFrame([dict(adduct='[M+H]+' if sign>0 else '[M-H]-',precursor_mz=prec,
                                       ms2_mzs=masses,ms2_normalized_intensities=intensity)])
                order=incoming
                if incoming and direct<.90:
                    scores,strength=nlc_scores(_nlc_spectra(obs),sm)
                    if scores is not None:
                        ordered,_=nlc_rerank(sm,scores,strength,protect=True)
                        mapping=dict(zip(sm,incoming))
                        order=[mapping[x] for x in ordered]
                out_nlc[mode]=order
                formulas=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(by_key[k].smiles)) for k in order]
                out_formula[mode]=[order[i] for i in evidence_order(formulas,neutral)]
            if records.get(ARMS[2]):
                row['orders'][ARMS[2]]=out_nlc
            if records.get(ARMS[3]):
                row['orders'][ARMS[3]]=out_formula

    if records.get(ARMS[8]) or records.get(ARMS[9]):
        for q,g in frame.groupby('query_id',sort=False):
            row=rows[q]
            for arm,kind in [(ARMS[8],'FACS_NEURAL'),(ARMS[9],'SDR')]:
                if not records.get(arm):
                    continue
                orders={}
                for mode in ('real','blind'):
                    incoming=row['orders'][ARMS[6]].get(mode)
                    if incoming is None:
                        orders[mode]=None
                        continue
                    info=row['tail_context'][mode]
                    cols=('base_neural','v3') if mode=='real' else ('blind_base_neural','blind_v3')
                    scores=dict(zip(g.key, zip(g[cols[0]],g[cols[1]])))
                    orders[mode]=order_tail(incoming,scores,kind,info['direct_lib_sim'],info['library_sim'],
                                           set(map(tuple,info['protected_forward_pairs'])),{})
                row['orders'][arm]=orders
