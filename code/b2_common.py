"""D5-05 shared library: model setup + FROZEN B2 construction (SM+NABC+Ridge+C-original+Candidate-Reuse), copied
VERBATIM (algorithm unchanged) from d5_04_varpro/code/d5_04_eval.py (which itself copied from
d5_01_confirmation/code/d5_eval.py via algorithm_triage/code/triage.py) so it can be imported as a library by
multiple D5-05 entry scripts. No D5-01..D5-04 file is modified; this is a fresh file under d5_05_onpolicy_quality/
that re-expresses the same frozen logic for reuse. Do not change head_err / alloc_levels / build_reuse semantics.
"""
import os, sys, math, time, zlib, json

R_ = os.path.expanduser('~/attncompress/research_direction_review')
VENDOR = R_ + '/method_design_sprint/mctc_revision/engineering_smoke_test/vendor/compaction'
MN = 'Qwen/Qwen3-4B-Instruct-2507'
NL, NH, NK, GG = 36, 32, 8, 4


class B2Env:
    def __init__(self, gpu):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ.setdefault('HF_HUB_CACHE', R_ + '/fast_sm_strong_baseline_validation/hfcache')
        os.chdir(VENDOR)
        sys.path.insert(0, VENDOR)
        for p in (R_ + '/fast_sm_nabc_integration/code', R_ + '/fast_sm_nabc_efficiency/code',
                  R_ + '/fast_sm_nabc_overnight_validation/code', R_ + '/d5_01_confirmation/code',
                  R_ + '/d5_03_efficient_grouped_kv/code', R_ + '/d5_04_varpro/code'):
            sys.path.insert(0, p)
        sys.path.insert(0, R_ + '/kv_algorithm_tournament/official_validation')
        import torch
        self.torch = torch
        import nabc_integration as NI
        import evaluation.qa_evaluator as QE
        from evaluation.utils import load_model_and_tokenizer, extract_full_kv_cache, format_question, parse_model_choice
        from models.generate import CompactedPrefixCache
        import grouped_kv_fixed as GK
        GK.MODE['align'] = 512
        self.NI, self.QE = NI, QE
        self.load_model_and_tokenizer = load_model_and_tokenizer
        self.extract_full_kv_cache = extract_full_kv_cache
        self.format_question = format_question
        self.parse_model_choice = parse_model_choice
        self.CompactedPrefixCache = CompactedPrefixCache
        self.GK = GK
        self.dev = 'cuda'
        self.model, self.tok = load_model_and_tokenizer(MN, self.dev, None, None)
        self.model.eval()
        self.hd = self.model.config.head_dim
        self.sd = math.sqrt(self.hd)
        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        self.alg = NI.NabcOptimized(lam=0.1, rho=None, use_batched=True, use_per_layer_batching=True)
        self.LET = [self.tok.encode(c, add_special_tokens=False)[0] for c in 'ABCD']
        self.ds = QE.load_dataset('quality')
        self.WO = [self.model.model.layers[l].self_attn.o_proj.weight.detach() for l in range(NL)]
        self.STAGE_A = R_ + '/output_gain_qa/results'

    # ---- copied verbatim from algorithm_triage/code/triage.py via d5_01/d5_04 d5_eval.py (C allocation; FROZEN)
    def head_err(self, q, Ka, Va, C1, beta, C2):
        torch = self.torch; dev = self.dev; sd = self.sd
        errs = torch.zeros(NK, device=dev)
        for i in range(0, q.shape[1], 512):
            qq = q[:, i:i + 512].float()
            of = torch.softmax(torch.einsum('knd,ktd->knt', qq, Ka) / sd, -1) @ Va
            oc = torch.softmax(torch.einsum('knd,ktd->knt', qq, C1.float()) / sd + beta.float()[:, None, :], -1) @ C2.float()
            errs += ((oc - of) ** 2).sum((1, 2))
        return errs / q.shape[1]

    def alloc_levels(self, e, w, t_levels):
        lv = [1] * NK
        E = lambda h, j: float(e[j, h] * w[h])
        while True:
            best = 0; bp = None
            for i in range(NK):
                if lv[i] == 2: continue
                for j in range(NK):
                    if j == i or lv[j] == 0: continue
                    gain = E(i, lv[i]) - E(i, lv[i] + 1); loss = E(j, lv[j] - 1) - E(j, lv[j])
                    if gain - loss > best + 1e-12: best = gain - loss; bp = (i, j)
            if bp is None: break
            lv[bp[0]] += 1; lv[bp[1]] -= 1
        return lv

    def level_candidates(self, Kl, Vl, a0, stop, tl, refq_l, fitq_l):
        K = Kl[:, a0:stop].contiguous(); Vv = Vl[:, a0:stop].contiguous(); cands = []
        es = {k: [] for k in fitq_l}
        for tt in tl:
            muk, beta, VB, _ = self.alg.compute_compacted_cache_batched(K, Vv, refq_l, tt)
            cands.append((muk, beta, VB))
            for k, q in fitq_l.items(): es[k].append(self.head_err(q, K.float(), Vv.float(), muk, beta, VB))
        return cands, {k: self.torch.stack(v).cpu() for k, v in es.items()}

    def build_reuse(self, Kf, Vf, a0, stop, t, refq, fitq, wsets):
        torch = self.torch
        tl = [max(8, int(round(0.5 * t))), t, int(round(1.5 * t))]
        outs = {n: [] for n in wsets}; infos = {n: [] for n in wsets}; maxc = 0
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for l in range(NL):
            cands, es = self.level_candidates(Kf[l], Vf[l], a0, stop, tl, refq[l], {k: v[l] for k, v in fitq.items()})
            maxc = max(maxc, sum(x.numel() * x.element_size() for c in cands for x in c))
            for n, (fk, ws) in wsets.items():
                lv = self.alloc_levels(es[fk], ws[l], tl); ths = [tl[j] for j in lv]
                outs[n].append(([cands[lv[h]][0][h] for h in range(NK)], [cands[lv[h]][1][h] for h in range(NK)],
                                 [cands[lv[h]][2][h] for h in range(NK)], ths))
                infos[n].append(ths)
            del cands
        torch.cuda.synchronize()
        return outs, infos, time.perf_counter() - t0, maxc

    def comp_cache(self, comp, seq_len):
        torch = self.torch
        layers = [(c1.to(self.dev, torch.bfloat16), b.to(self.dev, torch.bfloat16), c2.to(self.dev, torch.bfloat16)) for c1, b, c2 in comp]
        return self.CompactedPrefixCache(tuple(layers), original_seq_len=seq_len,
                                          pad_counts=torch.zeros(1, dtype=torch.long, device=self.dev),
                                          sliding_layer_indices=None, sliding_window=None)

    def fwd(self, cache, ids, keep=1):
        torch = self.torch
        n0 = cache.get_seq_length(); L = ids.shape[1]
        return self.model(input_ids=ids, attention_mask=torch.ones(1, n0 + L, device=self.dev, dtype=torch.long),
                           past_key_values=cache, cache_position=torch.arange(n0, n0 + L, device=self.dev),
                           use_cache=True, logits_to_keep=keep).logits[0].float()

    def nbytes(self, comp):
        return sum(x.numel() * x.element_size() for lay in comp for x in lay)

    def w_orig(self):
        hd = self.hd
        return [[float((self.WO[l][:, h * hd * GG:(h + 1) * hd * GG].float() ** 2).sum()) / (hd * GG) for h in range(NK)] for l in range(NL)]

    def load_article(self, idx):
        """Load article idx (DEV 42-65 range only), its frozen Stage-A B2 (b_base) cache, and prefill refq.
        Returns dict with A, T, a0, stop, key, t, Kf, Vf, refq, pkv, fctx."""
        A = self.ds[idx]
        sub = 'main_a' if idx <= 47 else 'main_b'
        seq_len, pkv, aidx, fctx, _ = self.extract_full_kv_cache(self.model, self.tok, A['article'], self.dev, model_name=MN)
        ctx_ids = self.tok(fctx, return_tensors='pt', add_special_tokens=False)['input_ids'].to(self.dev)
        T = ctx_ids.shape[1]; assert T == seq_len
        SV = self.torch.load(f'{self.STAGE_A}/{sub}/caches/b_base_{idx}.pt')
        a0, stop, key = SV['a0'], SV['stop'], SV['key']
        assert key == zlib.crc32(fctx.encode()) and SV['seq_len'] == T
        t = SV['comp'][0][0].shape[2] - a0 - (T - stop)
        refq = [self.torch.load(f'{self.STAGE_A}/qstash/{key}_{l}.pt').to(self.dev) for l in range(NL)]
        Kf = [pkv[l][0][0] for l in range(NL)]; Vf = [pkv[l][1][0] for l in range(NL)]
        return dict(A=A, T=T, a0=a0, stop=stop, key=key, t=t, Kf=Kf, Vf=Vf, refq=refq, pkv=pkv, fctx=fctx, sub=sub)

    def build_b2(self, art):
        """Build B2 (C-original + candidate reuse) cache for an already-loaded article dict. Returns
        (outs['orig'] per-layer (ck,cb,cv,ths), infos['orig'], t_r, maxc)."""
        Kf, Vf, a0, stop, t, refq = art['Kf'], art['Vf'], art['a0'], art['stop'], art['t'], art['refq']
        fq = [refq[l][:, self.torch.randperm(refq[l].shape[1], generator=self.torch.Generator().manual_seed(l))[:2048].to(self.dev)] for l in range(NL)]
        outs, infos, t_r, maxc = self.build_reuse(Kf, Vf, a0, stop, t, refq, {'in': fq}, {'orig': ('in', self.w_orig())})
        return outs['orig'], infos['orig'], t_r, maxc, fq
