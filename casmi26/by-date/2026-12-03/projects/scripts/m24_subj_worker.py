from rdkit import Chem
import math
from functools import lru_cache

request,output=map(Path,sys.argv[1:3])
deadline=float(sys.argv[3])
pred=FioraSpectrumPredictor(state.parent,'cuda:0')
pred.model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)
pred.model.eval()

@lru_cache(maxsize=2048)
def predict(s,ce):
    try:
        mol=Chem.MolFromSmiles(s)
        if mol is None or len(Chem.GetMolFrags(mol))!=1 or mol.GetNumBonds()>60 or Chem.GetFormalCharge(mol)!=0:
            return None
        return pred.predict(s,'[M-H]-',ce)
    except (RuntimeError,ValueError,TypeError,KeyError,IndexError,AttributeError):
        return None

def score(s,r):
    mo=[]
    for ce in r['ce']:
        p=predict(s,ce)
        if p is not None:
            mo.append(score_pair((r['mz'],r['it']),p)[0])
    return float(np.mean(mo)) if mo else None

values={}
skipped=0
start=time.monotonic()
with torch.no_grad():
    for mid,row in json.loads(request.read_text()).items():
        if time.time()>=deadline:
            break
        seq=[]
        for s in row['smiles']:
            if time.time()>=deadline:
                break
            seq.append(score(s,row['spec']))
        if len(seq)==len(row['smiles']):
            values[mid]=seq
            skipped+=sum(v is None for v in seq)
        if time.time()>=deadline:
            break
tmp=output.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(scores=values,skipped=skipped,secs=time.monotonic()-start),allow_nan=False))
tmp.replace(output)
