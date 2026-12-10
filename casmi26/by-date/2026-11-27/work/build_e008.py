import hashlib,json,ast
from pathlib import Path
g=Path('casmi26_gold')
d=g/'e008_handoff'; p=d/'experiments/e008'; out=p/'results';out.mkdir(exist_ok=True)
def read(folder):
 m=json.loads((folder/'kernel-metadata.json').read_bytes())
 raw=(folder/m['code_file']).read_bytes()
 return m,raw,json.loads(raw)
base,braw,b=read(g/'base_0509')
meta,raw,n=read(Path('work/e008-parent'))
def codes(x):return [''.join(c['source']) for c in x['cells'] if c['cell_type']=='code']
def sha(x):return hashlib.sha256(x).hexdigest()
assert codes(n)==codes(b)
att={k:meta[k] for k in ('dataset_sources','kernel_sources','competition_sources','model_sources')}
assert all(base[k]==v for k,v in att.items())
url='https://www.kaggle.com/code/'+meta['id']+'?scriptVersionId=373356014'
mf=dict(parent_url=url,scriptVersionId=373356014,version_label=1,source_sha256=sha(raw),base_source_sha256=sha(braw),
        code_cell_sha256=[sha(c.encode()) for c in codes(n)],code_cells_match_base=True,
        attachment_slugs=att,attachment_versions=n['metadata']['kaggle']['dataSources'],
        attachment_versions_note='IDs embedded in pulled notebook. Per-version IDs for the remaining restored metadata slugs were not exposed by CLI.',
        parent_version_resolution='Latest version label 1, exact internal ID 373356014 verified from Kaggle output listing pagination token.')
(out/'parent_manifest.json').write_text(json.dumps(mf,indent=2)+'\n')
nb=json.loads((p/'reserve_audit.ipynb').read_bytes())
for c in nb['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source']).replace("parent_script_version='373565175'","parent_script_version='373356014'")
 s=s.replace("(v.parent/'submission_before_vt.csv').is_file()]","(v.parent/'submission_before_vt.csv').is_file() and 'casmi26-lb-0-509-47-7m-virtual-natural-product' in v.parts]")
 s=s.replace("print(stats)",'''lengths=list(stats['per_query_counts'].values())
stats.update(vt_list_count=len(vt),candidate_lengths=dict(min=min(lengths),max=max(lengths),
             median=__import__('statistics').median(lengths),total=sum(lengths)),
             outside25_total_capped=sum(len(r['reserve']) for r in details),
             outside25_per_query={r['molecule_id']:len(r['reserve']) for r in details})
Path('/kaggle/working/e008_inventory.json').write_text(json.dumps(stats,indent=2))
print('E008|INVENTORY|'+json.dumps({k:v for k,v in stats.items() if k not in ('per_query_counts','outside25_per_query')},separators=(',',':')))''')
 ast.parse(s)
 c.update(source=s,outputs=[],execution_count=None)
dst=g/'e008_cpu';dst.mkdir(exist_ok=True)
(dst/'notebook.ipynb').write_text(json.dumps(nb))
m=dict(id='krishnaanchal/casmi26-e008-reserve-audit',title='CASMI26 E008 Reserve Audit',code_file='notebook.ipynb',
       language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=False,
       kernel_sources=[meta['id']],dataset_sources=['metric/rdkit-2026-3-3-wheel'])
(dst/'kernel-metadata.json').write_text(json.dumps(m))

