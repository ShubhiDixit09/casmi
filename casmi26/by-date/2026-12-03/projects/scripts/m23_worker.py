from rdkit import Chem

dst, idx_path, ce_path, meta_path = map(Path,sys.argv[1:5])
gpu = int(sys.argv[5])
end = float(sys.argv[6])
pred = FioraSpectrumPredictor(state.parent,'cuda:0')
pred.model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)
pred.model.eval()
idx = np.load(idx_path,mmap_mode='r')[gpu::2]
ce = np.load(ce_path,mmap_mode='r')
smiles = pd.read_parquet(meta_path,columns=['smiles']).smiles.tolist()
ready = time.time()
rows=[]
count=errors=0
shard=0


def progress():
    p=dst/f'progress{gpu}.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(n=count,ready=ready,invalid=errors)))
    tmp.replace(p)


def flush():
    global shard
    if not rows:
        return
    i,e,m,z,n = zip(*rows)
    path=dst/f'sim_neg_g{gpu}_s{shard:02}.npz'
    tmp=dst/f'.{path.stem}.temp.npz'
    np.savez_compressed(tmp,src_idx=np.asarray(i,np.int32),ce=np.asarray(e,np.float16),mz=np.stack(m),
                        it=np.stack(z),npeaks=np.asarray(n,np.uint8))
    tmp.replace(path)
    rows.clear()
    shard+=1


progress()
with torch.inference_mode():
    for j,ix in enumerate(idx):
        if count>=100000 or time.time()>=end:
            break
        s=smiles[ix]
        try:
            mol=Chem.MolFromSmiles(s)
            if mol is None or mol.GetNumBonds()>60 or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol)!=0:
                continue
            if any(a.GetAtomicNum() not in (1,6,7,8,9,15,16,17,35,53) for a in mol.GetAtoms()):
                continue
            mz,it=pred.predict(s,'[M-H]-',float(ce[ix]))
            keep=np.flatnonzero(np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0))
            if not len(keep):
                continue
            take=keep[np.argsort(-it[keep],kind='stable')[:64]]
            take=take[np.argsort(mz[take],kind='stable')]
            n=len(take)
            m,z=np.zeros(64,np.float16),np.zeros(64,np.float16)
            m[:n],z[:n]=mz[take],it[take]/it[take].max()
            rows.append((ix,ce[ix],m,z,n))
            count+=1
            if len(rows)>=10000:
                flush()
        except (RuntimeError,ValueError,TypeError,AttributeError,IndexError,KeyError,OverflowError):
            errors+=1
        if j%100==0:
            progress()
flush()
progress()
