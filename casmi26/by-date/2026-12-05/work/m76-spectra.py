from pathlib import Path
p=Path('casmi26_gold/m76_live_k0_backtest/panel_adapter.py')
s=p.read_text(encoding='utf-8-sig')
needle='    absent = set(schema.names)-set(selected)'
patch="""    if 'spectrum_id' in schema.names and 'spectrum_id' not in selected:
        dtype = schema.field('spectrum_id').type
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            selected['spectrum_id'] = [f'm76_spectrum_{i:08d}' for i in range(len(selected))]
        elif pa.types.is_integer(dtype):
            selected['spectrum_id'] = range(len(selected))
        else:
            raise ValueError(f'Unsupported spectrum_id dtype: {dtype}')
"""
if s.count(needle)!=1:raise ValueError('No schema check anchor')
s=s.replace(needle,patch+needle,1)
compile(s,str(p),'exec')
p.write_text(s,encoding='utf8')
