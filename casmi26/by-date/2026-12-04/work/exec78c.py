import json
from pathlib import Path
g=Path('casmi26_gold')
r=g/'m76_live_k0_backtest'
p=r/'shadow_input.py'
s=p.read_text(encoding='utf-8-sig').replace('import json\n','import json\nimport os\n')
a=s.index('    changed_parents')
b=s.index('    for rel, target in overrides.items():',a)
s=s[:a]+"""    shadow.mkdir(parents=True,exist_ok=False)
    for directory, dirs, files in os.walk(original, followlinks=True):
        current = Path(directory)
        rel_dir = current.relative_to(original)
        for name in dirs:
            (shadow/rel_dir/name).mkdir(parents=True,exist_ok=True)
        for name in files:
            rel = rel_dir/name
            target = overrides.get(rel, current/name)
            (shadow/rel).symlink_to(target.absolute())
    linked_dirs = [p for p in shadow.rglob('*') if p.is_symlink() and p.is_dir()]
    if linked_dirs:
        raise ValueError(f'Directory symlinks in M76 mirror: {linked_dirs[:5]}')
"""+s[b:]
s=s.replace('Mirror overridden ancestors and link each untouched subtree in place.','Mirror real directories and link leaf files, applying explicit overrides.').replace('pathlib recursive discovery does not descend directory symlinks','required file link is absent or points to the wrong asset')
compile(s,str(p),'exec')
p.write_text(s,encoding='utf8')
for name in ('panel_adapter.py','vt_branches.py'):
 compile((r/name).read_text(encoding='utf-8-sig'),name,'exec')
src=g/'sub_p2_0513_resid_s2'
n=json.loads((src/'notebook.ipynb').read_text(encoding='utf-8-sig'))
pre=''.join(n['cells'][0]['source']).replace('SUBP2_PREFLIGHT_PASS','M76_PIN_CHECK_PASS').replace('SUBP2_BASE_PINS_PASS','M76_BASE_PINS_PASS')
pre=pre.replace('PREFLIGHT_ONLY = False','PREFLIGHT_ONLY = True')
body=s+"""
base=Path(ORIGINAL)
working=Path('/kaggle/working')
comp=_pf_mount('', 'enveda-CASMI26-molecule-id-mass-spectra','competitions')
original_sample=comp/'sample_submission.csv'
probe=working/'m76_synthetic_override_probe.csv'
probe.write_text('molecule_id,smiles\\nprobe,C\\n')
shadow=make_shadow(base,SHADOW,{original_sample.relative_to(base):probe})
if (shadow/original_sample.relative_to(base)).read_bytes()!=probe.read_bytes():
    raise ValueError('Sample path override probe was not used')
wheel=next(p for p in _pf_mount('metric','rdkit-2026-3-3-wheel','datasets').rglob('*rdkit*.whl')
           if f'cp{sys.version_info.major}{sys.version_info.minor}' in p.name)
expected=[wheel,_pf_best,_pf_gl/'ckpt/glacier.pt',_pf_ice/'ckpt/gen.pt',_pf_ice/'ckpt/inten.pt',_pf_v3]
expected.extend(bundle/name for name in hashes)
for file in expected:
    verify_discovery(shadow,{file.name:file})
redirect_frozen(FROZEN_B64)
print('M76_SHADOW_DISCOVERY_PASS|dir_symlinks=0|rglob_rdkit_found=True|bundle=12/12|synthetic_override=PASS',flush=True)
"""
def cell(s):return dict(cell_type='code',source=s,metadata={},execution_count=None,outputs=[])
for x in (pre,body):compile(x,'M76 diagnostic','exec')
n['cells']=[cell(pre),cell(body)]
d=g/'m76_shadow_discovery_cpu';d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
m=json.loads((src/'kernel-metadata.json').read_text())
slug='casmi26-m76-shadow-discovery-cpu'
m.update(id='krishnaanchal/'+slug,title=slug,enable_gpu=False,enable_tpu=False,enable_internet=False)
m.pop('machine_shape',None)
(d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
