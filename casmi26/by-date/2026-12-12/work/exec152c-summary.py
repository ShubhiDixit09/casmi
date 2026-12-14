import csv,json
from pathlib import Path
p=Path('work/exec152c-e150-out')
def read(name):
    with (p/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
log=next(p.glob('*.log'),None)
if log:
    events=json.loads(log.read_text(encoding='utf8'))
    lines=''.join(e['data'] for e in events).splitlines()
    for s in lines:
        if 'parity' in s.lower() and len(s)<400: print(s)
    errors=[i for i,s in enumerate(lines) if s.startswith(('AssertionError','ValueError:','RuntimeError:','KeyError:','NameError:','TypeError:'))]
    if errors and not (p/'e150_paired.csv').exists():
        print('\n'.join(lines[max(0,errors[-1]-19):errors[-1]+1]))
        raise SystemExit
groups=('NP234','disjoint101','disjointNP75')
for r in read('e149_opportunity'):
    if r['group'] in (*groups,'disjointOther26'):
        print('OPP',*(r[k] for k in ('group','base','pair_oracle','derived','tail_ceiling','outage_sensitive')))
all_rows=[]
for name,arms in [('e149_paired',('m1_tail','bal','dual','frag','frag_shift','no_swap')),
                  ('e150_paired',('bond','depth','equal_depth','complement'))]:
    for r in read(name):
        if r['group'] not in groups or r['arm'] not in arms or r['base'] not in ('proxy','depth'):continue
        all_rows.append(r)
        print('ARM',r['group'],r['base'],r['arm'],*[r.get(k,'') for k in ('evaluable','shared_rows','MRR','delta','lo','hi','win','loss','first_lost','first_gained','less_best_sum','real_minus_blind')])
for r in read('e150_input_audit'):
    if r['cohort']=='M76_disjoint' and float(r['input_delta'])<0:
        print('LOSS',*(r[k] for k in ('q','natural_slice','sim','instrument','polarity','history_rank','K2_input_rank','proxy_rank','m1_tail_rank','trial_tail_delta')))
good=[]
for arm in ('m1_tail','bal','dual','frag','no_swap','bond','depth','equal_depth','complement'):
    z={r['group']:r for r in all_rows if r['arm']==arm and r['base']=='proxy'}
    metric=lambda c,k:float(z[c][k] or 'nan')
    if not (all(metric(c,'delta')>0 and metric(c,'real_minus_blind')>0 for c in groups[:2])
            and metric(groups[2],'delta')>=0 and any(metric(c,'less_best_sum')>0 and metric(c,'win')>1 for c in groups[:2])):continue
    if arm in ('bond','equal_depth') and any(metric(c,'delta')<=float(r['delta']) for c in groups[:2] for r in all_rows
        if r['group']==c and r['base']=='proxy' and r['arm'] in ('depth','frag_shift')):continue
    good.append(arm)
print('PROMOTE_E150_SUB_Q8='+','.join(good) if good else 'FINAL_HARD_FREEZE_Q6_59692608')

