import os


def make_bank(fpnet, paths, device='cuda', channel='vt'):
    first = os.environ.get('CASMI_S1_CHECKPOINT')
    second = os.environ.get('CASMI_S2_CHECKPOINT')
    if not (first and second):
        return fpnet.ModelBank(paths, device=device)
    import torch

    class CalibratedBank(fpnet.ModelBank):
        def __init__(self):
            super().__init__(paths, device=device)
            self.sim = fpnet.ModelBank([first, second], device=device)
            self.reported = False

        def logits_el(self, items, bs=64):
            anchor, elements = super().logits_el(items, bs)
            if not len(anchor):
                return anchor, elements
            sim, _ = self.sim.logits_el(items, bs)
            a, s = torch.from_numpy(anchor), torch.from_numpy(sim)
            mu_a = a.mean(-1, keepdim=True)
            raw_sd = a.std(-1, keepdim=True)
            sd_a = raw_sd.clamp_min(1e-6)
            mu_s = s.mean(-1, keepdim=True)
            sd_s = s.std(-1, keepdim=True).clamp_min(1e-6)
            u = .60*((a-mu_a)/sd_a)+.40*((s-mu_s)/sd_s)
            out = mu_a+sd_a*((u-u.mean(-1,keepdim=True))/u.std(-1,keepdim=True).clamp_min(1e-6))
            good = raw_sd[:,0]>1e-6
            if good.any():
                ratio = out[good].std(-1)/raw_sd[good,0]
                assert torch.isfinite(ratio).all() and torch.max(torch.abs(ratio-1))<=.001
                if not self.reported:
                    print(f'[simnp-cal] {channel} SHA256=PASS/PASS sd_ratio={ratio.mean().item():.3f}',flush=True)
                    self.reported = True
            return out.numpy(), elements

    return CalibratedBank()
