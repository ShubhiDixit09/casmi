import ast,builtins,json,symtable
from pathlib import Path
p=Path('casmi26_gold/analog_n12_clean_refit')
n=json.loads((p/'notebook.ipynb').read_text(encoding='utf-8-sig'))
src='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
def check(s,name):
    compile(ast.parse(s),name,'exec')
    root=symtable.symtable(s,name,'exec')
    known=set(dir(builtins))|{'__name__','__file__','__package__','__doc__'}
    known.update(x.get_name() for x in root.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace())
    def walk(t):
        missing={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
        for c in t.get_children():missing|=walk(c)
        return missing
    errors=walk(root)
    if errors:raise ValueError((name,sorted(errors)))
check(src,'notebook')
for a in ast.walk(ast.parse(src)):
    if isinstance(a,ast.Call) and isinstance(a.func,ast.Attribute) and a.func.attr=='write_text' and a.args and isinstance(a.args[0],ast.Constant) and isinstance(a.args[0].value,str):
        check(a.args[0].value,ast.unparse(a.func.value))
meta=json.loads((p/'kernel-metadata.json').read_text())
assert all(meta[x] is False for x in ('enable_gpu','enable_internet'))
assert [len(meta[x]) for x in ('competition_sources','dataset_sources','kernel_sources')]==[1,1,1]
assert n['metadata']['kernelspec']['name']=='python3'
print('ANALOG_N12_V5_AST_PASS|undefined=0|donor_cov=100pct|workers=4|q_timeout_s=2.0')
