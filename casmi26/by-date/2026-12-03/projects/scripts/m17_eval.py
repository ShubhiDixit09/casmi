class Stage2Evaluation(Evaluation):
    def __init__(self,D,PFP):
        super().__init__(D,PFP)
        reference = fpnet.ModelBank([str(S1_FILE)],device='cuda:1')
        self.s1 = np.concatenate([reference.logits_el(self.items[i:i+48])[0]
                                  for i in range(0,len(self.items),48)])
        self.cotrain = None

    def run(self,model,step,final=False):
        s2 = self.vectors(model)
        if step==33000:
            self.cotrain = s2.copy()
        names = ['fold0_solo','s1_solo','s2_solo','ens_s1_s2','ens_fold0_s2_w70','ens_3way']
        vectors = [self.fz,self.s1,s2,.5*self.s1+.5*s2,.30*self.fz+.70*s2,
                   .25*self.fz+.35*self.s1+.40*s2]
        polarity = np.asarray([r[2] for r in self.rows])
        if final:
            assert self.cotrain is not None
            names.append('ens_cotrain_final')
            vectors.append(.5*self.cotrain+.5*s2)
            self.vt_names = tuple(names)
            perm = np.arange(len(s2))
            for a in ('[M+H]+','[M-H]-'):
                idx = np.flatnonzero(polarity==a)
                perm[idx] = np.roll(idx,1)
            names.append('s2_blind')
            vectors.append(s2[perm])
        ranks = self.rank(*vectors)
        for a in ('[M+H]+','[M-H]-','Combined'):
            ix = polarity==a if a!='Combined' else np.ones(len(ranks),bool)
            mrr, recall = self.metrics(ranks[ix])
            line = [f'{name}={m:.6f},{r:.6f}' for name,m,r in zip(names,mrr,recall)]
            if final:
                line.append(f'delta_spec={mrr[2]-mrr[-1]:.6f}')
            emit('EVAL',f'step={step}',f'cumulative={46827+step}',f'cohort={a}',f'n={ix.sum()}',*line)
        score = self.metrics(ranks)[0][2]
        if score>self.best:
            self.best = score
            checkpoint(model,'best',step,score)
        if final:
            self.vt(step,*vectors[:-1])


S1_PIN = '1bac617ef8498f5879be8289bccd4ccaa15b7b435dc3974136f93ad76431b0ee'
S1_FILE = next(p for p in ROOT.rglob('fpnet_simnp_final.pt') if 'casmi-fpnet-simnp-holdout' in p.parts)


def stage1_model(device):
    with S1_FILE.open('rb') as stream:
        digest = __import__('hashlib').file_digest(stream,'sha256').hexdigest()
    if digest!=S1_PIN:
        raise RuntimeError(f'Stage 1 checkpoint SHA256 mismatch: {digest}')
    state = torch.load(S1_FILE,map_location='cpu',weights_only=True)
    assert state['step']==46827 and state['nbits']==10226 and state['d']==512
    assert state['heads']==8 and state['layers']==8
    model = fpnet.FPNet(state['nbits'],d=state['d'],heads=state['heads'],layers=state['layers'])
    model.load_state_dict(state['model'],strict=True)
    emit('WARM_START',f'sha256={digest}','seed=20261128','total_steps=44000')
    return model.to(device).train()


def stage2_lr(step,total=44000,warmup=1000,peak=.00015,floor=.000001):
    if step<=warmup:
        return peak*step/warmup
    progress = (step-warmup)/(total-warmup)
    return floor+(peak-floor)*.5*(1+math.cos(math.pi*progress))


def checkpoint(model,label,step,score=None):
    out = RUN/f'fpnet_simnp_s2_{label}.pt'
    tmp = out.with_suffix('.tmp')
    digest = save_model(model,tmp,step)
    torch.load(tmp,map_location='meta',weights_only=True)
    tmp.replace(out)
    extras = [f'mrr={score:.6f}'] if score is not None else []
    emit('CHECKPOINT',label,f'step={step}',f'sha256={digest}',*extras)
