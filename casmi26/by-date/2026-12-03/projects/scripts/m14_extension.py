from pathlib import Path
from casmi import chem


def emit(*parts):
    print('M14|'+'|'.join(map(str,parts)),flush=True)


PATHS = json.loads(Path('work/m14_paths.json').read_text())
ROOT = Path('/kaggle/input')
RUN = Path.cwd()
PREFLIGHT = args.max_steps == 200


class Simulated:
    def __init__(self,D):
        import pandas as pd
        from rdkit import Chem,RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog('rdApp.*')
        source = Path(PATHS['sim'])
        meta = pd.read_parquet(source/'sim_meta.parquet')
        self.mass = meta.exact_mass.to_numpy(np.float64)
        self.count = meta.n_peaks.to_numpy(np.int64)
        self.mz,self.it,self.fp,self.el = [np.load(source/f'sim_{key}.npy',mmap_mode='r')
                                          for key in ('mz','it','fp_sel','el')]
        assert self.fp.shape==(len(meta),1279) and self.fp.dtype==np.uint8
        assert self.el.shape==(len(meta),10) and self.el.dtype==np.float32
        assert np.isfinite(self.el).all() and np.all(self.el>=0) and np.all((1<=self.count)&(self.count<=64))
        manifest = json.loads((source/'manifest.json').read_text())
        bits = np.load('work/fp_bits.npy')
        assert manifest['fp_bit_indices_sha256']==__import__('hashlib').sha256(bits.tobytes()).hexdigest()
        assert manifest['elements']==traindata.ELEMS and manifest['n_total']==len(meta)
        self.adduct = chem.adduct_index('[M+H]+')
        lo,hi = self.mass*(1-10e-6),self.mass*(1+10e-6)
        self.lo = np.searchsorted(D.pmass,lo,'left')
        self.hi = np.searchsorted(D.pmass,hi,'right')
        pmeta = pd.read_parquet('work/pool_meta.parquet',columns=['key'])
        keys = dict(zip(pmeta.key,np.arange(len(pmeta))))
        self.pid = np.array([keys.get(k,-1) for k in meta.inchikey14])
        bad_mass = (self.pid<self.lo)|(self.pid>=self.hi)
        self.pid[bad_mass] = -1
        ix = np.random.default_rng(14).choice(len(meta),256,replace=False)
        expected = []
        for i in ix:
            mol = Chem.MolFromSmiles(meta.smiles.iloc[i])
            f = chem.parse_formula(CalcMolFormula(mol))
            expected.append([f.get(key,0) for key in traindata.ELEMS])
        parity = bool(np.allclose(self.el[ix],np.log1p(expected),atol=1e-6))
        real = D.elem[D.sid2pid[D.sid[D.tr]]].numpy()
        rm,rs = real.mean(axis=0,dtype=np.float64),real.std(axis=0,dtype=np.float64)
        sm,ss = self.el.mean(axis=0,dtype=np.float64),self.el.std(axis=0,dtype=np.float64)
        scale = bool(np.all(np.abs(rm-sm)<=2*np.maximum(rs,.1)) and np.all(ss<=3*np.maximum(rs,.1)))
        match = parity and scale
        emit('EL_CHECK','real_mean='+','.join(f'{v:.4f}' for v in rm),
             'sim_mean='+','.join(f'{v:.4f}' for v in sm),f'match={match}',
             'real_std='+','.join(f'{v:.4f}' for v in rs),'sim_std='+','.join(f'{v:.4f}' for v in ss))
        assert match,'element order or scale audit failed'

    def item(self,i):
        prec = self.mass[i]+1.007276
        n = self.count[i]
        mz,it = fpnet.prep_peaks(self.mz[i,:n].astype(np.float32),self.it[i,:n].astype(np.float32),prec)
        return dict(mz=mz,it=it,prec=prec,adduct_ix=self.adduct,ce=0.,ce_known=0.,n_merged=1,mode=1.)

    def negatives(self,D,ids):
        out = np.empty((len(ids),D.K),np.int64)
        for r,i in enumerate(ids):
            lo,hi,pid = self.lo[i],self.hi[i],self.pid[i]
            if pid>=0:
                out[r] = D.negatives(np.array([pid]))[0]
            elif hi-lo<=1:
                out[r] = D.rng.integers(0,len(D.pmass),D.K)
            else:
                out[r] = D.rng.integers(lo,hi,D.K)
                if hi-lo<8:
                    k = D.K//2
                    out[r,k:] = D.rng.integers(0,len(D.pmass),D.K-k)
        return out


def sim_worker(wid,q,mixed):
    torch.set_num_threads(1)
    D,S = G['D'],G['SIM']
    D.rng = np.random.default_rng(args.seed*1000+wid+1)
    ns = args.bs//4 if mixed else 0
    while True:
        ids = D.sample_ids(args.bs-ns)
        items = [D.item(int(i),args.merge_p,True) for i in ids]
        pos = D.sid2pid[D.sid[ids]]
        neg = D.negatives(pos)
        if ns:
            sim_ids = D.rng.choice(len(S.mass),ns,replace=False)
            items.extend(S.item(i) for i in sim_ids)
            pos = np.r_[pos,len(D.pmass)+sim_ids]
            neg = np.concatenate([neg,S.negatives(D,sim_ids)])
        q.put((tuple(t.numpy() for t in fpnet.collate(items,'cpu')),pos,neg))


def quantiles():
    lp = np.load(next(ROOT.rglob('vt_lp_e1.npy')),mmap_mode='r')
    pc = np.load(next(p for p in ROOT.rglob('vt_pc.npy') if 'casmi26-vt0' in p.parts),mmap_mode='r')
    assert len(lp)==len(pc)
    ids = np.sort(np.random.default_rng(14).choice(len(lp),1_000_000,replace=False))
    v,c = np.asarray(lp[ids],np.float64),np.asarray(pc[ids])
    q = []
    for k in (1,0):
        x = v[(c==k)&np.isfinite(v)]
        q.append(np.percentile(x,[50,75,90]) if len(x) else [float('nan')]*3)
    emit('VTLP_PC',*(f'pc{k}_p{p}={val:.6f}' for k,values in zip((1,0),q)
                     for p,val in zip((50,75,90),values)))


def save_model(model,path,step):
    fpnet.save_ckpt(str(path),model.module,step,extra=dict(args=vars(args)))
    with open(path,'rb') as fh:
        digest = __import__('hashlib').file_digest(fh,'sha256').hexdigest()
    return digest


def preflight_check(model,step,loss1,lossn,t0):
    assert step==200 and math.isfinite(loss1) and math.isfinite(lossn)
    speed = step/(time.time()-t0)
    dest = RUN/'fpnet_simnp_preflight.pt'
    save_model(model,dest,step)
    state = torch.load(dest,map_location='cpu',weights_only=True)
    del state
    bank = fpnet.ModelBank([str(dest)],device='cpu')
    del bank
    assert lossn<loss1,f'loss 200 {lossn:.5f} >= loss 1 {loss1:.5f}'
    emit('PREFLIGHT',f'loss1={loss1:.8f}',f'loss200={lossn:.8f}',f'steps_per_sec={speed:.9f}',
         f'proj_steps_4_8h={int(speed*4.8*3600)}','modelbank_ok=True')
