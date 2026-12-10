import ast,base64,gzip,hashlib,json
from pathlib import Path
import sys
g=Path('casmi26_gold');sys.path.insert(0,str(g/'scripts'))
from build_simnp_sub import source,cell_with,assignment,replace_once,replace_value,verify_cells
b=g/'sub_i0_base0511'; d=g/'sub_i1_0511_simnp_pubvt';d.mkdir(exist_ok=True)
nb=json.loads((b/'notebook.ipynb').read_bytes());cells=nb['cells']
c=cell_with(cells,'FROZEN_SHA256 = ');t=source(c)
raw=gzip.decompress(base64.b64decode(ast.literal_eval(assignment(t,'FROZEN_B64'))))
f=json.loads(raw);pub=cell_with(f['cells'],'write(CORE + V17_PATCH)')
path='/kaggle/working/_simnp_cal.py'
fac=f"__import__('runpy').run_path({path!r})['make_bank']"
pt=source(pub);rr=ast.literal_eval(assignment(pt,'RUNNER'))
rr=replace_once(rr,'fpnet.ModelBank(models + [fold0], device=dev)',f"{fac}(fpnet, models + [fold0], device=dev, channel='pubchem')")
compile(rr,'pubchem','exec');pub['source']=replace_value(pt,'RUNNER',rr)
verify_cells(f['cells'])
raw=json.dumps(f,ensure_ascii=False,separators=(',',':')).encode()
enc=base64.b64encode(gzip.compress(raw,mtime=0)).decode();assert gzip.decompress(base64.b64decode(enc))==raw
h=hashlib.sha256(raw).hexdigest()
t=replace_value(replace_value(t,'FROZEN_B64',enc),'FROZEN_SHA256',h)
nb.get('metadata',{}).get('casmi',{})['frozen_source_sha256']=h
spec=[('CASMI_S1_CHECKPOINT','casmi-fpnet-simnp-holdout','fpnet_simnp_final.pt','1bac617ef8498f5879be8289bccd4ccaa15b7b435dc3974136f93ad76431b0ee'),('CASMI_S2_CHECKPOINT','casmi-fpnet-simnp-s2','fpnet_simnp_s2_best.pt','26697878391a50690446c84f9f1ec41dad80b8be12502a593c26faed2791ac46')]
helper=(g/'scripts/m21_simnp.py').read_text()
t+='\n'+f'''import os
from pathlib import Path
specifications={spec!r}
verified={{}}
for env, slug, filename, expected in specifications:
    os.environ.pop(env,None)
    for p in Path('/kaggle/input').rglob(filename):
        if slug not in p.parts: continue
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==expected:
                verified[env]=str(p)
                break
if len(verified)==2:
    os.environ.update(verified)
    print('[simnp-cal] checkpoint SHA256=PASS/PASS',flush=True)
elif os.environ.get('KAGGLE_IS_COMPETITION_RERUN','').lower() not in ('1','true','yes'):
    raise RuntimeError('SimNP SHA256 checks did not verify both checkpoints')
else:
    print('[simnp-cal] checkpoint verification failed, using anchor',flush=True)
Path({path!r}).write_text({helper!r},encoding='utf8')
'''
c['source']=t
vt=cell_with(cells,'def _vt_overlay(is_rerun):');st=source(vt)
dct=ast.literal_eval(assignment(st,'_VT_FILES'))
vr=base64.b64decode(dct['vt_runner.py']).decode()
vr=replace_once(vr,'fpnet.ModelBank(models + [FOLD0], device=dev)',f'{fac}(fpnet, models + [FOLD0], device=dev)')
compile(vr,'vt_runner','exec');dct['vt_runner.py']=base64.b64encode(vr.encode()).decode()
vt['source']=replace_value(st,'_VT_FILES',dct)
verify_cells(cells)
raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode();assert len(raw)<1_000_000
(d/'notebook.ipynb').write_bytes(raw)
m=json.loads((b/'kernel-metadata.json').read_bytes());slug='casmi26-sub-i1-0511-simnp-pubvt'
m.update(id='krishnaanchal/'+slug,title=slug)
m['kernel_sources']+=['krishnaanchal/'+x[1] for x in spec]
(d/'kernel-metadata.json').write_text(json.dumps(m))
print('I1 bytes',len(raw))

