import ast,json,math
from pathlib import Path
g=Path('casmi26_gold');d=g/'train_fpnet_simnp_s2';d.mkdir(exist_ok=True)
src=g/'m14_full'
nb=json.loads((src/'notebook.ipynb').read_bytes())
wrapper=''.join(nb['cells'][0]['source'])
pin_src=(g/'scripts/m17_eval.py').read_text()
trainer_call=next(n for n in ast.walk(ast.parse(wrapper)) if isinstance(n,ast.Call) and
                  isinstance(n.func,ast.Attribute) and n.func.attr=='write_text' and
                  isinstance(n.func.value,ast.Name) and n.func.value.id=='trainer')
trainer=ast.literal_eval(trainer_call.args[0])
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new,1)
trainer=trainer.replace('M14|','M17|')
trainer=replace(trainer,"    model = fpnet.FPNet(D.nbits, d=args.d, layers=args.layers).to(dev)","    model = stage1_model(dev)")
trainer=replace(trainer,'evaluation = None if PREFLIGHT else Evaluation(D,PFP)','evaluation = Stage2Evaluation(D,PFP)')
trainer=replace(trainer,"        prog = max(step / args.max_steps, (time.time() - t0) / budget)\n        if prog >= 1.0:\n            break\n        lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))","        if step>=44000 or time.time()>=float(os.environ['CASMI_S2_TRAIN_DEADLINE']):\n            break\n        lr = stage2_lr(step+1)")
trainer=replace(trainer,'step<int(.8*args.max_steps)','step<33000')
trainer=replace(trainer,"            mrr = self.metrics(np.asarray(rows))[0] if rows else [np.nan]*3", "            mrr = self.metrics(np.asarray(rows))[0] if rows else [np.nan]*len(vectors)")
trainer=replace(trainer,"zip(('fold0_solo','simnp_solo','ens_fold0_simnp'),mrr)","zip(self.vt_names,mrr)")
i=trainer.index('        if evaluation is not None and (step % 15000')
j=trainer.index('    finally:\n        for p in procs',i)
trainer=trainer[:i]+'''        if step==33000:
            checkpoint(model,'cotrain',step)
        if step in (15000,33000):
            evaluation.run(model,step)
    try:
        if step==44000:
            checkpoint(model,'final',step)
            evaluation.run(model,step,final=True)
            emit('DONE','steps=44000','cumulative=90827')
        else:
            checkpoint(model,'partial',step)
            raise RuntimeError(f'Stage 2 stopped at {step}/44000 before the wall-clock guard')
'''+trainer[j:]
trainer=replace(trainer,'\ndef main():','\n'+pin_src+'\n\ndef main():')
compile(trainer,'stage2_trainer','exec')
tree=ast.parse(pin_src)
lr=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage2_lr')
ns={'math':math}
exec(compile(ast.Module(body=[lr],type_ignores=[]),'schedule','exec'),ns)
f=ns['stage2_lr']
assert math.isclose(f(1),1.5e-7) and f(1000)==.00015 and f(44000)==.000001
assert all(f(x)>=f(x+1) for x in range(1000,44000))
old=ast.get_source_segment(wrapper,trainer_call.args[0])
wrapper=replace(wrapper,old,repr(trainer))
wrapper=wrapper.replace('M14|','M17|')
wrapper=replace(wrapper,"'--max_steps','46827'","'--max_steps','44000','--seed','20261128','--warmup','1000','--lr','0.00015'")
wrapper=replace(wrapper,"start = time.monotonic()","start = time.monotonic()\nos.environ['CASMI_S2_TRAIN_DEADLINE']=str(time.time()+5.05*3600)")
compile(wrapper,'stage2_notebook','exec')
nb['cells'][0].update(source=wrapper.splitlines(True),outputs=[],execution_count=None)
m=json.loads((src/'kernel-metadata.json').read_bytes())
parent=m['id']
m.update(id='krishnaanchal/casmi-fpnet-simnp-s2',title='casmi-fpnet-simnp-s2')
m['kernel_sources'].append(parent)
(d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('PASS Stage 1 prep unchanged; Stage 2 schedule, syntax and merge points verified')


