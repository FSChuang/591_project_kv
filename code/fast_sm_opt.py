"""BatchedFastSMOpt: same mathematics / same interface as the frozen fast_sm_chunked.BatchedFastSMMem (lam=0.1, 12 Lloyd iters, k-means++ RNG stream, batched NNLS, ridge values,
chunked streaming), with the measured bottlenecks implemented by fused kernels. NEW isolated module; frozen files are imported read-only (nnls_from_stats, _solve_ridge, FastSMCentroidMerge fallback).
Changes (see REPORT.md):
 O1 P1/P2 score-chunk  : alpha folded into the GEMM (baddbmm, no separate /sd pass); P1 row-epilogue (logsumexp + in-place softmax) is ONE Triton kernel instead of logsumexp+sub_+exp_ eager passes.
 O2 P2 cluster log-mass: fused Triton kernel exp(S-lz_q) + atomic scatter-add into (H,t,c); uses the already known per-query logsumexp lz_q as stabiliser (no scatter amax / gather / sub / exp passes).
                          logmass = log(Z)+lz_q. Underflow guard: if any Z<1e-36 (float32 normal min 1.2e-38; measured min Z over all layers of 3 docs is 1e-34.5) the whole layer is recomputed with the frozen _lm_chunk path.
 O3 k-means++ seeding  : identical RNG stream (T exponentials per step, same generator, pre-drawn into a (t,T) buffer), 1 fused Triton kernel per step (distance update + per-head argmax of d2*wt/q) replacing ~12 eager kernels.
 O4 P3/P4/(small stats): chunk of the small (H,c,t) passes enlarged (FSMO_SMALLCHUNK, default 1024) -> fewer launches; only the fp32 summation order of accumulated statistics changes.
"""
import sys,os,math,torch,triton,triton.language as tl
A=os.path.expanduser('~/attncompress/research_direction_review')
for p in (A+'/fast_softmax_centroid_integration/trackB/code',A+'/fast_sm_overnight_development/trackC/code',A+'/centroid_improvement_sprint/trackA/code',A+'/kv_algorithm_tournament/official_validation'): sys.path.insert(0,p)
import fast_sm_chunked as FM
from fast_sm_chunked import nnls_from_stats,_lm_chunk
from fast_sm_cen import FastSMCentroidMerge
from fast_cen import _solve_ridge
DEFAULT_CHUNK=int(os.environ.get('FSMO_CHUNK','256')); P1_CHUNK=int(os.environ.get('FSMO_P1CHUNK','512')); SMALL_CHUNK=int(os.environ.get('FSMO_SMALLCHUNK','1024')); KM_FUSED=int(os.environ.get('FSMO_KM','1')); P2_FUSED=int(os.environ.get('FSMO_P2','1')); P1_FUSED=int(os.environ.get('FSMO_P1','1'))

# ---------------- P1 row epilogue: lz = logsumexp(S,row); S <- exp(S-lz) (in place) ----------------
@triton.jit
def _lse_exp_kernel(S,LZ,T,BLOCK:tl.constexpr):
    r=tl.program_id(0).to(tl.int64); base=S+r*T; offs=tl.arange(0,BLOCK)
    mv=tl.full([BLOCK],float('-inf'),tl.float32)
    for b in range(0,T,BLOCK):
        x=tl.load(base+b+offs,mask=b+offs<T,other=float('-inf')); mv=tl.maximum(mv,x)
    m=tl.max(mv,0); sv=tl.zeros([BLOCK],tl.float32)
    for b in range(0,T,BLOCK):
        x=tl.load(base+b+offs,mask=b+offs<T,other=float('-inf')); sv+=tl.exp(x-m)
    lz=tl.log(tl.sum(sv,0))+m; tl.store(LZ+r,lz)
    for b in range(0,T,BLOCK):
        x=tl.load(base+b+offs,mask=b+offs<T,other=0.0); tl.store(base+b+offs,tl.exp(x-lz),mask=b+offs<T)
def lse_exp_(S):
    H,c,T=S.shape; lz=torch.empty(H,c,device=S.device); _lse_exp_kernel[(H*c,)](S,lz,T,BLOCK=2048,num_warps=8); return lz

# ---------------- P2 fused cluster-mass kernel ----------------
@triton.jit
def _p2_kernel(St,LZ,ASG,Z,T,c,t,BT:tl.constexpr,BC:tl.constexpr):
    h=tl.program_id(0).to(tl.int64); tb=tl.program_id(1); cb=tl.program_id(2)
    ts=tb*BT+tl.arange(0,BT); cs=cb*BC+tl.arange(0,BC); mt=ts<T; mc=cs<c; m=mt[:,None]&mc[None,:]
    x=tl.load(St+(h*T+ts[:,None])*c+cs[None,:],mask=m,other=float('-inf')); lz=tl.load(LZ+h*c+cs,mask=mc,other=0.0)
    a=tl.load(ASG+h*T+ts,mask=mt,other=0); e=tl.exp(x-lz[None,:])
    tl.atomic_add(Z+(h*t+a[:,None])*c+cs[None,:],e,mask=m)
def p2_logmass(St,lzc,asg,t):
    """St (H,T,c) scores (scaled), lzc (H,c) contiguous per-query logsumexp, asg (H,T) int64 -> Z (H,t,c) of sum exp(S-lz)"""
    H,T,c=St.shape; Z=torch.zeros(H,t,c,device=St.device)
    _p2_kernel[(H,triton.cdiv(T,16),triton.cdiv(c,128))](St,lzc,asg,Z,T,c,t,BT=16,BC=128,num_warps=4); return Z

# ---------------- k-means++ seeding: fused step kernel ----------------
@triton.jit
def _km_step(K,WT,QN,ASGD,D2,IDX,PM,PI,CNT,JF,i,T,nblk,P,first,BT:tl.constexpr,D:tl.constexpr,NB:tl.constexpr):
    h=tl.program_id(0).to(tl.int64); b=tl.program_id(1)
    j=tl.load(IDX+h*P+i); ts=b*BT+tl.arange(0,BT); mt=ts<T; ds=tl.arange(0,D)
    kj=tl.load(K+(h*T+j)*D+ds); kt=tl.load(K+(h*T+ts[:,None])*D+ds[None,:],mask=mt[:,None],other=0.0)
    df=kt-kj[None,:]; dist=tl.sum(df*df,1)
    if first==0:
        dold=tl.load(D2+h*T+ts,mask=mt,other=float('inf')); dist=tl.minimum(dold,dist)
    tl.store(D2+h*T+ts,dist,mask=mt)
    wt=tl.load(WT+h*T+ts,mask=mt,other=0.0); q=tl.load(QN+ts,mask=mt,other=1.0)
    v=tl.where(mt,dist*wt/q,-1.0); mv=tl.max(v,0); mi=tl.argmax(v,0)
    tl.store(PM+h*NB+b,mv); tl.store(PI+h*NB+b,(b*BT+mi).to(tl.int32))
    done=tl.atomic_add(CNT+h,1,sem='acq_rel')
    if done==nblk-1:
        bs=tl.arange(0,NB); mb=bs<nblk
        pm=tl.load(PM+h*NB+bs,mask=mb,other=-1.0,cache_modifier='.cg'); pi=tl.load(PI+h*NB+bs,mask=mb,other=0,cache_modifier='.cg')
        gm=tl.max(pm,0); gb=tl.argmax(pm,0); jn=tl.sum(tl.where(bs==gb,pi,0),0).to(tl.int64)
        jn=tl.where(gm>0,jn,tl.load(JF).to(tl.int64))
        tl.store(IDX+h*P+i+1,jn); tl.store(CNT+h,0)
@torch.no_grad()
def kmeans_pp_idx(K,wt,P,seed=0):
    """K (H,T,d) fp32, wt (H,T) normalised. returns idx (H,P): identical selection rule + RNG stream as fast_cen.kmeans_batched."""
    H,T,d=K.shape; dev=K.device; g=torch.Generator(device=dev).manual_seed(seed); ar=torch.arange(H,device=dev)
    qb=torch.empty(P,T,device=dev)
    for i in range(P): qb[i].exponential_(1,generator=g)       # same T-sized draws, same order as the sequential original
    jf=qb.argmin(1).to(torch.int32)                             # uniform-fallback choice argmax((1/T)/q) == argmin(q)
    idx=torch.empty(H,P,dtype=torch.long,device=dev); idx[:,0]=(wt/qb[0]).argmax(1)
    d2=torch.empty(H,T,device=dev); PM=torch.empty(H,triton.cdiv(T,64)*1,device=dev); NB=triton.next_power_of_2(triton.cdiv(T,64)); PM=torch.empty(H,NB,device=dev); PI=torch.empty(H,NB,dtype=torch.int32,device=dev)
    cnt=torch.zeros(H,dtype=torch.int32,device=dev); nblk=triton.cdiv(T,64); grid=(H,nblk)
    for i in range(P-1):
        _km_step[grid](K,wt,qb[i+1],None,d2,idx,PM,PI,cnt,jf[i+1:],i,T,nblk,P,1 if i==0 else 0,BT=64,D=d,NB=NB,num_warps=4)
    return idx
def kmeans_fused(K,wt,P,iters=12,seed=0):
    H,T,d=K.shape; dev=K.device; ar=torch.arange(H,device=dev); wt=wt/wt.sum(1,keepdim=True)
    idx=kmeans_pp_idx(K,wt,P,seed); C=K[ar[:,None],idx].clone()
    for _ in range(iters):
        a=torch.cdist(K,C).argmin(2); off=(a+ar[:,None]*P).reshape(-1)
        m=torch.zeros(H*P,device=dev).index_add_(0,off,wt.reshape(-1)).view(H,P); S=torch.zeros(H*P,d,device=dev).index_add_(0,off,(K*wt[:,:,None]).reshape(-1,d)).view(H,P,d)
        C=torch.where(m[:,:,None]>0,S/m.clamp_min(1e-30)[:,:,None],C)
    return torch.cdist(K,C).argmin(2)

class BatchedFastSMOpt:
    def __init__(self,lam=0.1,kmeans_iters=12,seed=0,chunk=None,small_chunk=None,p1_chunk=None,**kw): self.lam,self.it,self.seed=lam,kmeans_iters,seed; self.chunk=chunk or DEFAULT_CHUNK; self.c1=p1_chunk or P1_CHUNK; self.sc=small_chunk or SMALL_CHUNK; self.stats={}
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; n=Qf.shape[1]; sd=math.sqrt(d); isd=1.0/sd; dev=K.device; c=self.chunk; sl=[(i,min(i+c,n)) for i in range(0,n,c)]; c1=self.c1; sl1=[(i,min(i+c1,n)) for i in range(0,n,c1)]
        sl2=[(i,min(i+self.sc,n)) for i in range(0,n,self.sc)]
        x0=Qf.mean(1)
        # ---- P1
        lzf=torch.empty(H,n,device=dev); O=torch.empty(H,n,d,device=dev); msum=torch.zeros(H,T,device=dev); KT=Kf.transpose(1,2); Sbuf=torch.empty(H,c1,T,device=dev)
        for i,j in sl1:
            cc=j-i; S=Sbuf if cc==c1 else torch.empty(H,cc,T,device=dev)
            torch.baddbmm(S,Qf[:,i:j],KT,beta=0,alpha=isd,out=S)
            if P1_FUSED: lzf[:,i:j]=lse_exp_(S)
            else: lz=torch.logsumexp(S,2); lzf[:,i:j]=lz; S.sub_(lz[:,:,None]).exp_()
            msum+=S.sum(1); O[:,i:j]=torch.bmm(S,Vf)
        del Sbuf
        mass=msum/n; wt=0.9*mass+0.1/T
        asg=(kmeans_fused if KM_FUSED else FM.kmeans_batched)(Kf,wt,t,iters=self.it,seed=self.seed); ar=torch.arange(H,device=dev)
        cnt=torch.zeros(H,t,device=dev).scatter_add_(1,asg,torch.ones(H,T,device=dev))
        if not bool((cnt>0).all()):
            o=FastSMCentroidMerge(lam=self.lam,kmeans_iters=self.it,seed=self.seed); outs=[o.compute_compacted_cache(K[h],V[h],queries[h],t) for h in range(H)]
            P=max(len(x[3]) for x in outs); C1=torch.zeros(H,P,d,dtype=dt,device=dev); b=torch.full((H,P),float('-inf'),dtype=dt,device=dev); C2=torch.zeros(H,P,d,dtype=dt,device=dev)
            for h,x in enumerate(outs): m=x[0].shape[0]; C1[h,:m]=x[0]; b[h,:m]=x[1]; C2[h,:m]=x[2]
            return C1,b,C2,torch.arange(P,device=dev)[None].expand(H,P)
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a0=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        k0=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d); del e,om,s0
        # ---- P2
        idx=asg[:,:,None]; w=1.0/n
        D_sumsq=torch.zeros(H,d,d,device=dev); rhs=torch.zeros(H,d,t,device=dev); sumFm=torch.zeros(H,t,device=dev); sumD=torch.zeros(H,d,device=dev); k0T=k0.transpose(1,2)
        zmin=torch.full((),float('inf'),device=dev); Stbuf=torch.empty(H,T,c,device=dev) if P2_FUSED else None
        for i,j in sl:
            cc=j-i; Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]
            if P2_FUSED:
                St=Stbuf if cc==c else torch.empty(H,T,cc,device=dev); torch.baddbmm(St,Kf,Qc.transpose(1,2),beta=0,alpha=isd,out=St)
                Z=p2_logmass(St,lzf[:,i:j].contiguous(),asg,t); zmin=torch.minimum(zmin,Z.min()); Fm=(torch.log(Z)+lzf[:,i:j].contiguous()[:,None,:]).transpose(1,2).contiguous(); del Z
            else: Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
            D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1)
            Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        del Stbuf
        if P2_FUSED and bool(zmin<1e-36):     # underflow guard -> frozen path for the whole layer (exactness over speed)
            self.stats['p2_fallback']=self.stats.get('p2_fallback',0)+1
            D_sumsq.zero_(); rhs.zero_(); sumFm.zero_(); sumD.zero_()
            for i,j in sl:
                Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]; Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
                D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1); Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        Sig=D_sumsq*w/d; rhs=rhs*w/sd; lamabs=self.lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
        G=Sig+lamabs[:,None,None]*torch.eye(d,device=dev); kt=k0+_solve_ridge(G,rhs).transpose(1,2)
        b=(sumFm-(kt@sumD[:,:,None])[:,:,0]/sd)*w; a=b; muk=kt
        # ---- P3
        KM=muk.transpose(1,2); G0=torch.zeros(H,t,t,device=dev); XtY=torch.zeros(H,t,1,device=dev)
        for i,j in sl2:
            l=a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd; l-=lzf[:,i:j,None]; X=torch.exp(l.clamp_(max=30.0)); G0+=X.transpose(1,2)@X; XtY+=X.sum(1)[:,:,None]; del X,l
        a=nnls_from_stats(a,G0,XtY); del G0
        # ---- P4
        Gv=torch.zeros(H,t,t,device=dev); R=torch.zeros(H,t,d,device=dev)
        for i,j in sl2:
            p=torch.softmax(a[:,None,:]+((Qf[:,i:j]-x0[:,None])@KM)/sd,2); Gv+=p.transpose(1,2)@p; R+=p.transpose(1,2)@O[:,i:j]; del p
        Gv=Gv+(1e-3*Gv.diagonal(dim1=1,dim2=2).mean(1))[:,None,None]*torch.eye(t,device=dev); muv=_solve_ridge(Gv,R)
        beta=a-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),muv.to(dt),torch.arange(t,device=dev)[None].expand(H,t)
