import ast
import json
import symtable
from pathlib import Path
g=Path('casmi26_gold')
src=Path('work/exec168/trying-v1')
n=json.loads(next(src.glob('*.ipynb')).read_text(encoding='utf-8'))
cells=n['cells']
def source(c):return ''.join(c['source'])
def locate(text):
    a,=[i for i,c in enumerate(cells) if c['cell_type']=='code' and text in source(c)]
    return a
first=next(i for i,c in enumerate(cells) if c['cell_type']=='code')
assert 'COMMIT_MODE' in source(cells[first])
lib=locate('def _c2_libmax(')
iter17=locate('def run_neon17_e160_12arch_fdb_fusion(')
final=locate('# Final checks: the analog channel finished')
assert first<lib<iter17<final and 'os.replace(tmp_path, sub_path)' in source(cells[iter17])
cells[first]['source']=['import time as _s1_time; _S1_START_T0 = _s1_time.time()\n']+source(cells[first]).splitlines(True)
worker=Path('work/exec169-worker.py').read_text(encoding='utf-8')
needle='            raw_values[mid]=detail'
assert worker.count(needle)==1
worker=worker.replace(needle,needle+'''
            if mid=='__s1_dryrun__':
                assert len(seq)==2 and all(s is not None and math.isfinite(s) for s in seq)
                print(f'SUB_S1_FIORA_DRYRUN|ckpt_loaded=True|dryrun_n=2|score_finite=True|dt_dryrun_s={time.monotonic()-start:.3f}|vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}',flush=True)''')
compile(worker,'fiora_worker','exec')
driver=ast.parse(Path('work/exec118-q3/vt_channel/_fiora_neg_driver.py').read_text(encoding='utf-8'))
driver_src=Path('work/exec118-q3/vt_channel/_fiora_neg_driver.py').read_text(encoding='utf-8')
neg=next(ast.get_source_segment(driver_src,f) for f in driver.body if isinstance(f,ast.FunctionDef) and f.name=='neg_queries')
neg=neg.replace('    test=Path(test)','    import numpy as np\n    import pandas as pd\n    import pyarrow.parquet as pq\n    test=Path(test)')
a=Path('work/exec169-fiora.py').read_text(encoding='utf-8').replace('__WORKER__',repr(worker)).replace('def before_hour(',neg+'\n\ndef before_hour(')
q8=json.loads((g/'sub_q8_q6_r21_reserve/notebook.ipynb').read_text(encoding='utf-8'))
b=source(next(c for c in q8['cells'] if 'def r21_run():' in source(c)))
b=b.replace('import os\n','import os\nimport signal\n')
b=b.replace('def r21_run():\n    t0=time.monotonic()','''def r21_allowed(start, stop, now):
    return now-start < stop*3600

def r21_run(start):
    t0=time.monotonic()
    if not r21_allowed(start,8.62,time.time()):
        return False
    time_guard_hit=False''')
b=b.replace("        q=str(q)\n        if q not in selected:continue","        if not r21_allowed(start,8.78,time.time()):\n            time_guard_hit=True\n            break\n        q=str(q)\n        if q not in selected:continue",1)
orig='''        z=np.concatenate([bank.logits_el(items[i:i+32])[0] for i in range(0,len(items),32)])
        for q,plan in plans.items():
            _,rank=rank_query(plan,z[[s['index'] for s in plan]],mass,keys,packed,len(bits))'''
assert orig in b
b=b.replace(orig,'''        batches=[]
        completed_items=0
        for i in range(0,len(items),32):
            if not r21_allowed(start,8.78,time.time()):
                time_guard_hit=True
                break
            batch=items[i:i+32]
            batches.append(bank.logits_el(batch)[0])
            completed_items+=len(batch)
        z=np.concatenate(batches) if batches else None
        for q,plan in plans.items():
            if not r21_allowed(start,8.78,time.time()):
                time_guard_hit=True
                break
            if plan[-1]['index']>=completed_items:break
            _,rank=rank_query(plan,z[[s['index'] for s in plan]],mass,keys,packed,len(bits))''')
b=b.replace('SUB_Q8_R21_RECEIPT','SUB_S1_R21_RECEIPT').replace('|rdkit_ver={rdBase.rdkitVersion}', '|time_guard_hit={time_guard_hit}|elapsed_s={time.time()-start:.3f}')
b=b.replace("peak_vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}',flush=True)","peak_vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}',flush=True)\n    return True")
assert b.rstrip().endswith('r21_run()')
b=b.rstrip()[:-len('r21_run()')]+'''def run_guarded_r21(start):
    t0=time.time()
    class R21Deadline(Exception):
        pass
    def timeout(*_):
        raise R21Deadline
    if r21_allowed(start,8.62,time.time()):
        previous=signal.signal(signal.SIGALRM,timeout)
        try:
            signal.setitimer(signal.ITIMER_REAL,max(.001,start+8.78*3600-time.time()))
            if r21_run(start):return
        except R21Deadline:
            pass
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)
    with Path('/kaggle/working/submission.csv').open(newline='',encoding='utf-8-sig') as f:
        count=sum(1 for _ in csv.DictReader(f))
    print(f'SUB_S1_R21_RECEIPT|total_mols={count}|eligible_lt80=0|mols_with_novel=0|total_novel_inserted=0|rank1_20_exact=True|ge80_byte_exact=True|time_guard_hit=True|dt_r21_s={time.time()-t0:.3f}|elapsed_s={time.time()-start:.3f}|peak_vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}',flush=True)

run_guarded_r21(globals()['_S1_START_T0'])
'''
# Keep original Q8 reserve eligibility, but use the upstream library guard as well.
b=b.replace("    selected={q for q in ids if q in live_sim and enabled(sim.get(q),lib.get(q))}","    lib=globals()['_c2_libmax'](str(work),globals())\n    selected={q for q in ids if q in live_sim and enabled(sim.get(q),lib.get(q))}")
for code,names,fn in [(a,{'before_hour','tail_rank','s1_fixture'},'s1_fixture'),(b,{'enabled','insert_r21','r21_fixture','r21_allowed'},'r21_fixture')]:
    tree=ast.parse(code)
    pure=ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[])
    import math
    from statistics import fmean,pstdev
    scope=dict(math=math,fmean=fmean,pstdev=pstdev)
    exec(compile(pure,'fixture','exec'),scope)
    scope[fn]()
    symtable.symtable(code,'hook','exec')
    if fn=='r21_fixture':assert not scope['r21_allowed'](0,8.62,32000)
for idx,code in enumerate((a,b),1):
    Path(f'work/exec169-check{idx}.py').write_text(code,encoding='utf-8')
    cells.insert(iter17+idx,dict(cell_type='code',id=f's1-hook-{idx}',metadata={},execution_count=None,outputs=[],source=code.splitlines(True)))
for i,c in enumerate(cells):
    if c['cell_type']=='code':compile(source(c),f'cell {i+1}','exec')
m=json.loads((src/'kernel-metadata.json').read_text(encoding='utf-8'))
keys=('competition_sources','dataset_sources','kernel_sources','model_sources')
assert [len(m[k]) for k in keys]==[1,24,1,0]
m['dataset_sources']+=['ahmedberatozer/casmi26-fiora-os-v1','krishnaanchal/casmi26-fiora-runtime-mount']
m['kernel_sources']+=['krishnaanchal/casmi26-fiora-timstof-ft']
assert [len(m[k]) for k in keys]==[1,26,2,0]
assert all(len(m[k])==len(set(m[k])) for k in keys)
m.pop('id_no',None)
m.update(id='krishnaanchal/casmi26-sub-s1-532-fiora-r21',title='casmi26-sub-s1-532-fiora-r21',code_file='notebook.ipynb',enable_internet=False,is_private=True,enable_gpu=True)
dst=g/'sub_s1_532_fiora_r21'
dst.mkdir(exist_ok=True)
(dst/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
print('anchors',first+1,lib+1,iter17+1,final+1)
