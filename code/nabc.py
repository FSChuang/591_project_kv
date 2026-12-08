"""NABC: Normalized Attention Bias Calibration (pilot). NEW module; BatchedFastSMOpt and all frozen code are imported read-only.
Only the parent's global NNLS mass calibration (stage P3) is replaced. P1,P2 (copied verbatim), P4 (verbatim ridge value fit) unchanged.
Parent P3 (verified in fast_sm_opt.py / fast_sm_chunked.nnls_from_stats): X_qj=exp(a_j+(q-x0).kt_j/sd - lz_q) (clamped logit<=30),
  min_{w in [0.05,20]^t} ||X w - 1||^2 (uniform query weights, 3 active-set rounds, ridge 1e-3*mean diag, ONE equation per query = total mass fraction ->1), a <- a+log w.
NABC: beta* = argmin_beta mean_q KL(pi_q || softmax_j(S_qj+beta_j)), S=(q-x0).kt/sd, pi_qj = cluster mass fraction of ORIGINAL attention.
  Solved by matrix scaling (IPF) in log space: beta_j += log(c_j/a_j), a=mean_q P^_qj, c=mean_q pi_qj (uniform weights = parent's weights).
  Gauge: beta is only defined up to +const. During iterations beta is recentred (mean 0); the returned a_j is shifted so that mean_q lse_j(S+beta) = mean_q lz_q (calibration full-cache logZ).
  Softmax outputs are gauge invariant; the shift only fixes the persisted absolute offset (same log-mass-bias format as the parent's a) and the logZ diagnostic."""
import sys,os,math,time,torch
sys.path.insert(0,os.path.expanduser('~/attncompress/research_direction_review/fast_sm_key_construction_improvement/trackA/code'))
import fast_sm_opt as O
from fast_sm_opt import lse_exp_
from fast_cen import _solve_ridge
from fast_sm_chunked import nnls_from_stats,_lm_chunk
from fast_sm_cen import FastSMCentroidMerge

# ---------------- pure-math (dtype generic) ----------------
def _wnorm(w,n,like):
    if w is None: return None
    return (w/w.sum(-1,keepdim=True)).to(like.dtype)
def marginal(S,beta,w=None,chunk=4096,acc=torch.float64):
    """a_j = sum_q w_q softmax_j(S_q+beta)  -> (H,t) in dtype acc"""
    H,n,t=S.shape; a=torch.zeros(H,t,dtype=acc,device=S.device)
    for i in range(0,n,chunk):
        P=torch.softmax(S[:,i:i+chunk]+beta[:,None,:],2)
        a+=(P.sum(1,dtype=acc) if w is None else (P*w[:,i:i+chunk,None].to(P.dtype)).sum(1,dtype=acc))
    return a/n if w is None else a
def target_marginal(Pi,w=None,acc=torch.float64):
    return Pi.mean(1,dtype=acc) if w is None else (Pi*w[:,:,None].to(Pi.dtype)).sum(1,dtype=acc)
def kl_objective(S,Pi,beta,w=None,chunk=4096):
    """per head sum_q w_q KL(pi_q||P_q) (float64)"""
    H,n,t=S.shape; tot=torch.zeros(H,dtype=torch.float64,device=S.device)
    for i in range(0,n,chunk):
        L=(S[:,i:i+chunk]+beta[:,None,:]).double(); lp=torch.log_softmax(L,2); p=Pi[:,i:i+chunk].double()
        ent=torch.where(p>0,p*torch.log(p.clamp_min(1e-300)),torch.zeros_like(p)); kl=(ent-p*lp).sum(2)
        tot+=(kl.sum(1)/n) if w is None else (kl*w[:,i:i+chunk].double()).sum(1)
    return tot
def lse_rows(S,beta,chunk=4096):
    return torch.cat([torch.logsumexp(S[:,i:i+chunk]+beta[:,None,:],2) for i in range(0,S.shape[1],chunk)],1)
def nabc_ipf(S,Pi,beta0=None,w=None,max_iter=300,tol=1e-6,floor=1e-30,bclamp=80.0,chunk=4096):
    """Matrix scaling / IPF. S,Pi: (H,n,t). w: optional (H,n) query weights summing to 1 (None=uniform 1/n). Returns beta (H,t) (mean-0 gauge), info dict (all python/torch scalars).
    Convergence per head: max_j |a_j-c_j| <= tol (a,c accumulated in float64). Failure = not converged after max_iter (recorded, objective untouched).
    Safeguards (recorded, objective unchanged): ratio uses floor on a,c; beta clamped to +-bclamp after recentring (only active for slots with c_j~0)."""
    H,n,t=S.shape; dev=S.device; dt=S.dtype
    beta=torch.zeros(H,t,dtype=dt,device=dev) if beta0 is None else beta0.clone().to(dt)
    beta-=beta.mean(1,keepdim=True)
    c=target_marginal(Pi,w); iters=torch.zeros(H,dtype=torch.long,device=dev); conv=torch.zeros(H,dtype=torch.bool,device=dev); nclamp=torch.zeros(H,dtype=torch.long,device=dev)
    lc=torch.log(c.clamp_min(floor))
    for it in range(max_iter+1):
        act=(~conv).nonzero()[:,0]
        if act.numel()==0: break
        a=marginal(S[act],beta[act],None if w is None else w[act],chunk)
        err=(a-c[act]).abs().max(1).values; done=err<=tol
        conv[act[done]]=True; iters[act]=it
        if it==max_iter: break
        keep=~done
        if keep.any():
            ai=act[keep]; step=(lc[ai]-torch.log(a[keep].clamp_min(floor))).to(dt); nb=beta[ai]+step; nb-=nb.mean(1,keepdim=True)
            cl=nb.abs()>bclamp; nclamp[ai]+=cl.sum(1); beta[ai]=nb.clamp(-bclamp,bclamp)
    a=marginal(S,beta,w,chunk); err=(a-c).abs().max(1).values; sel=c>1e-3; rel=torch.where(sel,(a/c.clamp_min(1e-300)-1).abs(),torch.zeros_like(c)).max(1).values
    info=dict(iters=iters.tolist(),converged=conv.tolist(),n_failed=int((~conv).sum()),final_marg_max_abs=err.tolist(),final_marg_max_rel_c_gt_1e3=rel.tolist(),n_slots_c_below_floor=(c<floor).sum(1).tolist(),n_beta_clamped=nclamp.tolist())
    return beta,info
def gauge_align(S,beta,lz,w=None,chunk=4096):
    """shift beta by const per head so that sum_q w_q lse_j(S+beta) = sum_q w_q lz_q. returns aligned beta"""
    l=lse_rows(S,beta,chunk).double(); n=l.shape[1]
    d=((lz.double()-l).mean(1) if w is None else ((lz.double()-l)*w.double()).sum(1))
    return beta+d[:,None].to(beta.dtype)

class BatchedFastSMNABC(O.BatchedFastSMOpt):
    """mode: 'off' -> parent verbatim; 'ctrl' -> copy path, NNLS (arm A) with stage timers; 'nabc' -> copy path, NABC bias + ridge refit (arm B) with stage timers;
    'record' -> A and B (and C=B bias + A values) from the very same P1/P2/S statistics; diag filled; returns arm B tuple."""
    def __init__(self,mode='off',max_iter=300,tol=1e-6,**kw):
        super().__init__(**kw); self.mode=mode; self.max_iter=max_iter; self.tol=tol; self.diag={}
    def _p4(self,a,Qf,x0,KM,Ov,sl2,sd,t):
        H=a.shape[0]; dev=a.device; d=Ov.shape[2]
        Gv=torch.zeros(H,t,t,device=dev); R=torch.zeros(H,t,d,device=dev)
        for i,j in sl2:
            p=torch.softmax(a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd,2); Gv+=p.transpose(1,2)@p; R+=p.transpose(1,2)@Ov[:,i:j]; del p
        Gv=Gv+(1e-3*Gv.diagonal(dim1=1,dim2=2).mean(1))[:,None,None]*torch.eye(t,device=dev); return _solve_ridge(Gv,R)
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        self.stats={}
        if self.mode=='off': return super().compute_compacted_cache_batched(K,V,queries,t)
        mode=self.mode; useA=mode in('ctrl','record'); useB=mode in('nabc','record'); tm=time.perf_counter; sy=torch.cuda.synchronize
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; n=Qf.shape[1]; sd=math.sqrt(d); isd=1.0/sd; dev=K.device; c=self.chunk; sl=[(i,min(i+c,n)) for i in range(0,n,c)]; c1=self.c1; sl1=[(i,min(i+c1,n)) for i in range(0,n,c1)]
        sl2=[(i,min(i+self.sc,n)) for i in range(0,n,self.sc)]
        x0=Qf.mean(1); sy(); T0=tm()
        # ---- P1..P2: verbatim parent copy; the only addition is storing pi (cluster attention fractions) when NABC is used
        lzf=torch.empty(H,n,device=dev); Ov=torch.empty(H,n,d,device=dev); msum=torch.zeros(H,T,device=dev); KT=Kf.transpose(1,2); Sbuf=torch.empty(H,c1,T,device=dev)
        for i,j in sl1:
            cc=j-i; S=Sbuf if cc==c1 else torch.empty(H,cc,T,device=dev)
            torch.baddbmm(S,Qf[:,i:j],KT,beta=0,alpha=isd,out=S)
            if O.P1_FUSED: lzf[:,i:j]=lse_exp_(S)
            else: lz=torch.logsumexp(S,2); lzf[:,i:j]=lz; S.sub_(lz[:,:,None]).exp_()
            msum+=S.sum(1); Ov[:,i:j]=torch.bmm(S,Vf)
        del Sbuf
        mass=msum/n; wt=0.9*mass+0.1/T
        asg=(O.kmeans_fused if O.KM_FUSED else O.FM.kmeans_batched)(Kf,wt,t,iters=self.it,seed=self.seed); ar=torch.arange(H,device=dev)
        cnt=torch.zeros(H,t,device=dev).scatter_add_(1,asg,torch.ones(H,T,device=dev))
        if not bool((cnt>0).all()):
            self.stats['empty_cluster_fallback']=1; return super().compute_compacted_cache_batched(K,V,queries,t)
        sy(); T1=tm()
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a0=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        k0=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d); del e,om,s0
        idx=asg[:,:,None]; w=1.0/n
        D_sumsq=torch.zeros(H,d,d,device=dev); rhs=torch.zeros(H,d,t,device=dev); sumFm=torch.zeros(H,t,device=dev); sumD=torch.zeros(H,d,device=dev); k0T=k0.transpose(1,2)
        Pi=torch.empty(H,n,t,device=dev) if useB else None
        zmin=torch.full((),float('inf'),device=dev); Stbuf=torch.empty(H,T,c,device=dev) if O.P2_FUSED else None
        for i,j in sl:
            cc=j-i; Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]
            if O.P2_FUSED:
                St=Stbuf if cc==c else torch.empty(H,T,cc,device=dev); torch.baddbmm(St,Kf,Qc.transpose(1,2),beta=0,alpha=isd,out=St)
                Z=O.p2_logmass(St,lzf[:,i:j].contiguous(),asg,t); zmin=torch.minimum(zmin,Z.min()); Fm=(torch.log(Z)+lzf[:,i:j].contiguous()[:,None,:]).transpose(1,2).contiguous(); del Z
            else: Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
            if useB: Pi[:,i:j]=(Fm-lzf[:,i:j,None]).exp()
            D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1)
            Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        del Stbuf
        if O.P2_FUSED and bool(zmin<1e-36):
            self.stats['p2_fallback']=self.stats.get('p2_fallback',0)+1
            D_sumsq.zero_(); rhs.zero_(); sumFm.zero_(); sumD.zero_()
            for i,j in sl:
                Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]; Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
                if useB: Pi[:,i:j]=(Fm-lzf[:,i:j,None]).exp()
                D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1); Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        Sig=D_sumsq*w/d; rhs=rhs*w/sd; lamabs=self.lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
        G=Sig+lamabs[:,None,None]*torch.eye(d,device=dev); kt=k0+_solve_ridge(G,rhs).transpose(1,2)
        b=(sumFm-(kt@sumD[:,:,None])[:,:,0]/sd)*w; a=b; muk=kt
        KM=muk.transpose(1,2); sy(); T2=tm()
        # ---- P3 (replaced stage)
        aA=aB=None; tA=tB=0.0
        if useA:
            sy(); t0=tm(); G0=torch.zeros(H,t,t,device=dev); XtY=torch.zeros(H,t,1,device=dev)
            for i,j in sl2:
                l=a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd; l-=lzf[:,i:j,None]; X=torch.exp(l.clamp_(max=30.0)); G0+=X.transpose(1,2)@X; XtY+=X.sum(1)[:,:,None]; del X,l
            aA=nnls_from_stats(a,G0,XtY); del G0; sy(); tA=tm()-t0
        if useB:
            sy(); t0=tm(); Sm=torch.empty(H,n,t,device=dev)
            for i,j in sl2: Sm[:,i:j]=((Qf[:,i:j]-x0[:,None])@KM)/sd
            Pi/=Pi.sum(2,keepdim=True)         # rows sum to 1 up to fp32 round-off of exp(log Z - lz); renormalised exactly
            bet,info=nabc_ipf(Sm,Pi,beta0=a,max_iter=self.max_iter,tol=self.tol)
            aB=gauge_align(Sm,bet,lzf); sy(); tB=tm()-t0
            self.stats['nabc']=info
        # ---- P4 (parent ridge value fit, verbatim code via _p4)
        sy(); t0=tm()
        VA=self._p4(aA,Qf,x0,KM,Ov,sl2,sd,t) if useA else None
        VB=self._p4(aB,Qf,x0,KM,Ov,sl2,sd,t) if useB else None
        sy(); T4=tm()-t0
        self.stats.update(t_p12_s=T2-T0,t_p1_kmeans_s=T1-T0,t_p3_nnls_s=tA,t_p3_nabc_s=tB,t_p4_s=T4,finite=True)
        if mode=='record':
            self.diag.update(muk=muk.clone(),a_ridge=a.clone(),aA=aA.clone(),aB=aB.clone(),VA=VA.clone(),VB=VB.clone(),asg=asg.clone(),lzf_cal=lzf.clone())
            self.stats['finite']=bool(all(torch.isfinite(x).all() for x in (muk,aA,aB,VA,VB)))
        arm=(aA,VA) if mode=='ctrl' else (aB,VB)
        beta=arm[0]-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),arm[1].to(dt),torch.arange(t,device=dev)[None].expand(H,t)
