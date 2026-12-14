from pathlib import Path
p=Path('work/exec150-build.py')
s=p.read_text(encoding='utf8')
s=s.replace("b=cell(1)","""a=a.replace("                DIAG_ITEMS[tag,q]=", "                prior_to_swap=fuse(start,masked,sim,neg,swap=False)\\n                proxy_swapped=sim<.70 and prior_to_swap[0]!=ref[0]\\n                DIAG_ITEMS[tag,q]=")
a=a.replace("keys[q]))\\n", "keys[q]),proxy_swapped)\\n",1)
b=cell(1)""")
s=s.replace("DIAG_ION_AST_PASS|undefined=0|rdkit_first=True|symmetry_selftest=PASS|mounts=0/2/3|clean_v4g_only=True","DIAG_ION_V3_AST_PASS|undefined=0|rdkit_first=True|glacier_gate=MED1E3_MAX1E2|csv_export=True|mounts=0/2/3")
p.write_text(s,encoding='utf8')
p=Path('work/exec150-runtime-tail.py')
s=p.read_text()
s=s.replace('    pd.DataFrame(records).to_parquet(temp,index=False)\n    temp.replace(p)','''    table=pd.DataFrame(records)
    table.to_parquet(temp,index=False)
    temp.replace(p)
    csv=p.with_suffix('.csv')
    tmp_csv=csv.with_suffix('.csv.tmp')
    table.to_csv(tmp_csv,index=False)
    tmp_csv.replace(csv)''')
s=s.replace("    arms['DIAG_BINARY_T15']",'''    for model,short in [('ICEBERG','ICE'),('GLACIER','GL')]:
        single=dat[dat.model.eq(model)].set_index(['panel','q'])
        arms[f'DIAG_{short}_ONLY_T15']=(single.contrast.ge(.15)&single.n_diag.ge(2)).reindex(mean.index,fill_value=False)
    # Veto orientation is pre-swap incumbent A to challenger B. Capture order is the reverse.
    veto_contrast=-mean
    swapped=dat.groupby(['panel','q']).proxy_swapped.first()
    arms['DIAG_SWAP_VETO']=swapped & veto_contrast.le(-.15) & stats.n_diag.ge(2)
    arms['DIAG_BINARY_T15']''')
# Veto when the diagnostic favors the pre-swap incumbent, i.e. favors proxy rank 2.
s=s.replace('veto_contrast.le(-.15)','veto_contrast.le(-.15)')
s=s.replace('if key in cached and value is not None:errors.append(abs(value-cached[key]))','if key in cached and value is not None:errors.append((q,sid,abs(value-cached[key])))')
a=s.index('                max_diff=max(errors')
b=s.index('                prec={}',a)
s=s[:a]+'''                diffs=[v for _,_,v in errors]
                median,p95=(np.quantile(diffs,[.5,.95]) if diffs else (np.nan,np.nan))
                max_diff=max(diffs,default=float('nan'))
                worst=sorted(errors,key=lambda row:row[2],reverse=True)[:3]
                print(f'DIAG_NATIVE_PARITY|model={model}|batch={label}|n={len(errors)}|median_abs_diff={median}|p95_abs_diff={p95}|max_abs_diff={max_diff}|worst3={worst}|peak_vram_mib={peak}',flush=True)
                if label=='warmup':
                    if not errors:print('DIAG_PARITY_KEYS',sample,list(k for k in cached if k[-1]==channel)[:5],flush=True)
                    limit=1e-4 if model=='ICEBERG' else 1e-2
                    assert len(errors)>=10 and max_diff<=limit and (model=='ICEBERG' or median<=1e-3),(model,len(errors),median,max_diff)
                    if model=='GLACIER' and max_diff>1e-3:print('GLACIER_WITHIN_BATCH_DRIFT',flush=True)
'''+s[b:]
s=s.replace('_,margin,swap_rr=items[tag,q]','_,margin,swap_rr,proxy_swapped=items[tag,q]').replace('margin=margin,swap_rr=swap_rr,**metrics','margin=margin,swap_rr=swap_rr,proxy_swapped=proxy_swapped,**metrics')
p.write_text(s,encoding='utf8')
