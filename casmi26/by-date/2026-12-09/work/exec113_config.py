import ast,base64,hashlib,json,re,zlib
from pathlib import Path
root=Path('casmi26_gold')
cpu=root/'m76_q2_cpu_dissect/notebook.ipynb'
q2=root/'sub_q2_0516_allpol_fioraent/notebook.ipynb'
log=Path('work/exec113-dissect.log').read_text(encoding='utf-8-sig')
parity=re.search(r'PARITY_MAX_DIFF=([.\deE+-]+)',log)
if not parity or float(parity[1])>=1e-6:raise RuntimeError('CPU parity gate unavailable or failed')
rows={}
for line in log.splitlines():
 if not line.startswith('M76_EXACT|'):continue
 fields=dict(x.split('=',1) for x in line.split('|')[1:])
 rows[fields['arm']]=fields
if len(rows)!=20:raise RuntimeError(f'Incomplete CPU scorecard: {len(rows)}/20')
def choose(names,minimum):
 return max((rows[k] for k in names if float(rows[k]['d_ENT'])>=minimum
             and int(rows[k]['rescues_ENT'])>int(rows[k]['damages_ENT']) and float(rows[k]['blind_delta'])>0),
             key=lambda r:(float(r['d_ENT']),r['arm']),default=None)
swap=None  # Harvested flip audit shadowed the physics input; exclude invalid swap arms.
form=choose((k for k in rows if k.startswith('formula_')),.0015)
tau=float(swap['arm'].split('_')[-1]) if swap else .30
form_rule=(form['arm'].rsplit('_',1)[0],float(form['arm'].rsplit('_',1)[1])) if form else None
n=json.loads(q2.read_text(encoding='utf-8-sig'))
c=n['cells'][32];s=''.join(c['source'])
def literal(text,key):
 return next(ast.literal_eval(a.value) for a in ast.parse(text).body if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in a.targets))
encoded=literal(s,'_Q1_FUSION_Z')
f=zlib.decompress(base64.b64decode(encoded)).decode()
f=f.replace('ENABLE_UNANIMOUS_SWAP = False',f'ENABLE_UNANIMOUS_SWAP = {bool(swap)}')
f=f.replace('SWAP_TAU = 0.30',f'SWAP_TAU = {tau:.2f}\nSPEC_FORM_RULE = {form_rule!r}')
# Use the very same gated rule implementation as the cached CPU scorecard.
src=''.join(json.loads(cpu.read_text())['cells'][0]['source'])
node=next(a for a in ast.walk(ast.parse(src)) if isinstance(a,ast.FunctionDef) and a.name=='apply_rule')
rule=ast.get_source_segment(src,node)
rule=rule.replace('def apply_rule(q,order,data,rule):','def apply_rule(q,order,data,rule,direct,meta,identify,get_formula):')
f=f.replace('def _run_e143():',rule+'\n\n\ndef _run_e143():',1)
at=f.index('        _new_preds =')
f=f[:at]+"""        _fiora_q2={}
        _q2_meta={q:('/'.join(sorted({str(r.ionization_mode).lower() for r in rows})),) for q,rows in _qrows.items()}
        if ENABLE_UNANIMOUS_SWAP or SPEC_FORM_RULE is not None:
            from _fiora_neg_driver import run_scores
            _req={q:cs for q,cs in _top25_by_mid.items() if _direct_lib_sim.get(q,1.)<SWAP_SIM_SHIELD}
            _fx=run_scores(_req,_test_pq,'q2_vote')
            _fiora_q2={q:dict(zip(_req[q],values,strict=True)) for q,values in _fx.items()}
"""+f[at:]
a=f.index('            if ENABLE_UNANIMOUS_SWAP:')
b=f.index('            assert len(_reord)',a)
f=f[:a]+"""            if ENABLE_UNANIMOUS_SWAP or SPEC_FORM_RULE is not None:
                _channel_map=dict(zip(NEURAL,_neural))
                _channel_map.update(iceberg=_id,glacier=_gd,fiora=_fiora_q2.get(_mid,{}))
                if SPEC_FORM_RULE is not None:
                    _reord,_=apply_rule(_mid,_reord,_channel_map,SPEC_FORM_RULE,_direct_lib_sim,_q2_meta,_swap_key,lambda sm:_identify(sm)[1] or None)
                if ENABLE_UNANIMOUS_SWAP:
                    _reord,_=apply_rule(_mid,_reord,_channel_map,('unanimous',SWAP_TAU),_direct_lib_sim,_q2_meta,_swap_key,lambda sm:_identify(sm)[1] or None)
"""+f[b:]
f=f.replace("if not ENABLE_UNANIMOUS_SWAP and _audit['rank1_flips']:", "if not ENABLE_UNANIMOUS_SWAP and (SPEC_FORM_RULE is None or SPEC_FORM_RULE[0]=='formula_keep') and _audit['rank1_flips']:")
compile(ast.parse(f),'q2-overlay','exec')
s=s.replace(encoded,base64.b64encode(zlib.compress(f.encode(),9)).decode())
c['source']=s.splitlines(keepends=True)
for i,cell in enumerate(n['cells']):
 if cell['cell_type']=='code':compile(ast.parse(''.join(cell['source'])),f'cell{i}','exec')
frozen=literal(''.join(n['cells'][6]['source']),'FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
m=json.loads((q2.parent/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
# Audit the changed overlay against the declared notebook dependencies.
import symtable,builtins
t=symtable.symtable(f,'q2-overlay','exec')
known=set(dir(builtins))|{'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}
known|={x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
def undefined(table):
 missing={(table.get_name(),x.get_name()) for x in table.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
 for ch in table.get_children():missing|=undefined(ch)
 return missing
assert not undefined(t),undefined(t)
q2.write_text(json.dumps(n,indent=1,ensure_ascii=False),encoding='utf-8')
print(f'SUBQ2_PUSH_AST_PASS|undefined=0|swap={bool(swap)}|tau={tau:.2f}|spec_form={bool(form)}')
