"""Memory-efficient Fast+SM ('fast_sm_cen_mem'). Same mathematics as fast_sm_cen.BatchedFastSM; the (H,n,T) score/softmax tensors and (H,n,t) per-query
intermediates are never materialised for the full n: everything is streamed over calibration-query chunks (chunk size QC) and the sufficient statistics
(normal-equation matrices) are accumulated.  Identical k-means (same RNG stream), identical NNLS iteration, identical Cholesky solves.
Exactness notes (see REPORT.md): softmax over T is fully inside a chunk (full-row logsumexp, not online) -> exact per query; only the SUMMATION ORDER of the
accumulated statistics over queries changes (float32 chunk partial sums).  Bit-different at ~1e-6 relative level, like GPU-atomic nondeterminism.
Passes over queries:  P1 (S chunk: lzf, softmax mass, O=P@V)  ->  kmeans (K only) ->  P2 (cluster log-mass Fm chunk: SM key-fit statistics)  ->
P3 (NNLS Gram X^T X, X^T 1)  ->  P4 (value ridge Gram p^T p, p^T O).  Each pass recomputes small (H,c,t) tensors; the only O(T) per-chunk tensor is (H,T,c)/(H,c,T) in P1/P2."""
import sys,os,math,torch
A=os.path.expanduser('~/attncompress/research_direction_review')
sys.path.insert(0,A+'/fast_softmax_centroid_integration/trackB/code')
import fast_sm_cen as FS
from fast_sm_cen import FastSMCentroidMerge
from fast_cen import kmeans_batched,_solve_ridge
DEFAULT_CHUNK=int(os.environ.get('FSM_CHUNK','256'))
print('[fast_sm_chunked] default chunk',DEFAULT_CHUNK,flush=True)
class FastSMCentroidMergeMem(FastSMCentroidMerge):
    def name(self): return "FastSMCentroidMem"
def _lm_chunk(Qc,K,asg,P,idx,sd):
    """cluster log-mass for a query chunk: Qc (H,c,d) -> (H,c,P)  (identical arithmetic to cluster_logmass_b on that slice)"""
    H,T,d=K.shape; c=Qc.shape[1]; St=(K@Qc.transpose(1,2))/sd; ix=idx.expand(H,T,c)
    mx=torch.full((H,P,c),-1e30,device=K.device).scatter_reduce(1,ix,St,'amax'); St.sub_(mx.gather(1,ix)).exp_()
    Z=torch.zeros(H,P,c,device=K.device).scatter_add_(1,ix,St); return (torch.log(Z)+mx).transpose(1,2)
def nnls_from_stats(a,G0,XtY,lo=0.05,hi=20.0,ridge=1e-3):
    """identical to fast_cen.refit_mass_b after X^T X / X^T 1 have been formed"""
    H,P=a.shape; dev=a.device
    w=torch.ones(H,P,device=dev); free=torch.ones(H,P,dtype=torch.bool,device=dev); active=torch.ones(H,dtype=torch.bool,device=dev); eye=torch.eye(P,device=dev)
    for _ in range(3):
        nf=free.sum(1); active=active&(nf>0)
        if not active.any(): break
        fm=free.float(); wfix=w*(~free).float()
        rhs=(XtY[:,:,0]-(G0@wfix[:,:,None])[:,:,0])*fm
        dm=(G0.diagonal(dim1=1,dim2=2)*fm).sum(1)/nf.clamp_min(1).float(); rid=(ridge*dm+1e-12)
        Gm=G0*fm[:,:,None]*fm[:,None,:]+rid[:,None,None]*eye*fm[:,:,None]+(1-fm)[:,:,None]*eye
        wf=_solve_ridge(Gm,rhs[:,:,None])[:,:,0]
        fin=torch.isfinite(wf).all(1)&active
        w=torch.where(fin[:,None]&free,wf,w); w=torch.where(fin[:,None],w.clamp(lo,hi),w)
        newfree=(w>lo+1e-6)&(w<hi-1e-6); free=torch.where(fin[:,None],newfree,free); active=fin&(free.sum(1)>0)
        if (~fin).any(): raise FloatingPointError('non-finite NNLS solve; use per-head fallback')
    return a+torch.log(w)
class BatchedFastSMMem:
    def __init__(self,lam=0.1,kmeans_iters=12,seed=0,chunk=None,**kw): self.lam,self.it,self.seed=lam,kmeans_iters,seed; self.chunk=chunk or DEFAULT_CHUNK
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; n=Qf.shape[1]; sd=math.sqrt(d); dev=K.device; c=self.chunk; sl=[(i,min(i+c,n)) for i in range(0,n,c)]
        x0=Qf.mean(1)
        # ---- P1: lzf, softmax-mass, O=P@V without storing P
        lzf=torch.empty(H,n,device=dev); O=torch.empty(H,n,d,device=dev); msum=torch.zeros(H,T,device=dev)
        KT=Kf.transpose(1,2)
        for i,j in sl:
            S=Qf[:,i:j]@KT/sd; lz=torch.logsumexp(S,2); lzf[:,i:j]=lz; S.sub_(lz[:,:,None]).exp_()   # P chunk (== softmax up to the last-ulp of exp(x-lse))
            msum+=S.sum(1); O[:,i:j]=S@Vf; del S
        mass=msum/n; wt=0.9*mass+0.1/T
        asg=kmeans_batched(Kf,wt,t,iters=self.it,seed=self.seed); ar=torch.arange(H,device=dev)
        cnt=torch.zeros(H,t,device=dev).scatter_add_(1,asg,torch.ones(H,T,device=dev))
        if not bool((cnt>0).all()):
            o=FastSMCentroidMerge(lam=self.lam,kmeans_iters=self.it,seed=self.seed); outs=[o.compute_compacted_cache(K[h],V[h],queries[h],t) for h in range(H)]
            P=max(len(x[3]) for x in outs); C1=torch.zeros(H,P,d,dtype=dt,device=dev); b=torch.full((H,P),float('-inf'),dtype=dt,device=dev); C2=torch.zeros(H,P,d,dtype=dt,device=dev)
            for h,x in enumerate(outs): m=x[0].shape[0]; C1[h,:m]=x[0]; b[h,:m]=x[1]; C2[h,:m]=x[2]
            return C1,b,C2,torch.arange(P,device=dev)[None].expand(H,P)
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a0=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        k0=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d); del e,om,s0
        # ---- P2: SM key fit statistics  (Sig=D^T D/(n d), rhs=D^T R/(n sd), sumFm)
        idx=asg[:,:,None]; w=1.0/n
        D_sumsq=torch.zeros(H,d,d,device=dev); rhs=torch.zeros(H,d,t,device=dev); sumFm=torch.zeros(H,t,device=dev); sumD=torch.zeros(H,d,device=dev)
        k0T=k0.transpose(1,2)
        for i,j in sl:
            Dc=Qf[:,i:j]-x0[:,None]; Fm=_lm_chunk(Qf[:,i:j],Kf,asg,t,idx,sd)
            D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1)
            Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        Sig=D_sumsq*w/d; rhs=rhs*w/sd; lamabs=self.lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
        G=Sig+lamabs[:,None,None]*torch.eye(d,device=dev); kt=k0+_solve_ridge(G,rhs).transpose(1,2)
        # b = w * sum_q (Fm - D kt^T/sd) = w*(sumFm - sumD kt^T/sd)
        b=(sumFm-(kt@sumD[:,:,None])[:,:,0]/sd)*w; a=b  # (the original returned (kt,b); b is the returned intercept == new log-mass init)
        muk=kt
        # ---- P3: NNLS Gram stats
        KM=muk.transpose(1,2); G0=torch.zeros(H,t,t,device=dev); XtY=torch.zeros(H,t,1,device=dev)
        for i,j in sl:
            l=a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd; l-=lzf[:,i:j,None]; X=torch.exp(l.clamp_(max=30.0)); G0+=X.transpose(1,2)@X; XtY+=X.sum(1)[:,:,None]; del X,l
        a=nnls_from_stats(a,G0,XtY); del G0
        # ---- P4: value ridge stats
        Gv=torch.zeros(H,t,t,device=dev); R=torch.zeros(H,t,d,device=dev)
        for i,j in sl:
            p=torch.softmax(a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd,2); Gv+=p.transpose(1,2)@p; R+=p.transpose(1,2)@O[:,i:j]; del p
        Gv=Gv+(1e-3*Gv.diagonal(dim1=1,dim2=2).mean(1))[:,None,None]*torch.eye(t,device=dev); muv=_solve_ridge(Gv,R)
        beta=a-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),muv.to(dt),torch.arange(t,device=dev)[None].expand(H,t)
def patch_wrapper(chunk=None):
    from compaction.compaction_methods.per_layer_head import PerLayerHeadCompaction as W
    old=W._get_batched_algorithm_map
    def m(self):
        r=old(self); r[FastSMCentroidMergeMem]=(lambda **kw: BatchedFastSMMem(chunk=chunk,**kw)) if chunk else BatchedFastSMMem; return r
    W._get_batched_algorithm_map=m
