"""Fast centroid compaction: identical mathematics/RNG stream to cen_algo.CentroidMergeCompaction.
Change: weighted k-means++ seeding is made sync-free (no int()/.sum()>0 host syncs per seed; indices stay on GPU), which removed ~76% of runtime.
Variant fast2 additionally fuses nothing else; Lloyd/NNLS/ridge are unchanged (they cost ~15%)."""
import sys,os,math,torch
sys.path.insert(0,os.path.expanduser('~/attncompress/research_direction_review/kv_algorithm_tournament/official_validation'))
from cen_algo import CentroidMergeCompaction,PK
@torch.no_grad()
def kmeans_fast(K,wt,P,iters=12,seed=0):
    T=K.shape[0]; g=torch.Generator(device=K.device).manual_seed(seed); wt=wt/wt.sum()
    idx=torch.empty(P,dtype=torch.long,device=K.device)
    j=torch.multinomial(wt,1,generator=g); idx[0]=j[0]; d2=((K-K[j])**2).sum(1)
    uni=torch.full_like(wt,1.0/T)
    for i in range(1,P):
        p=d2*wt; s=p.sum(); p=torch.where(s>0,p/s.clamp_min(1e-38),uni)
        j=torch.multinomial(p,1,generator=g); idx[i]=j[0]; d2=torch.minimum(d2,((K-K[j])**2).sum(1))
    C=K[idx].clone()
    for _ in range(iters):
        a=torch.cdist(K,C).argmin(1); m=torch.zeros(P,device=K.device).index_add_(0,a,wt); S=torch.zeros_like(C).index_add_(0,a,K*wt[:,None]); C=torch.where(m[:,None]>0,S/m.clamp_min(1e-30)[:,None],C)
    return torch.cdist(K,C).argmin(1)
class FastCentroidMerge(CentroidMergeCompaction):
    def name(self): return "FastCentroidMerge"
    @torch.no_grad()
    def compute_compacted_cache(self,K,V,queries,t,attention_bias=None):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); d=Kf.shape[1]; T=Kf.shape[0]
        x0=Qf.mean(0); mass=torch.softmax(Qf@Kf.T/math.sqrt(d),1).mean(0); wt=0.9*mass+0.1/T
        asg=kmeans_fast(Kf,wt,t,iters=self.it,seed=self.seed); M=PK.build(Kf,Vf,x0,asg,0)
        M=PK.refit_mass(M,Qf,Kf); M=PK.refit_values(M,Qf,Kf,Vf)
        Kc=M['muk']; beta=M['a']-(Kc@x0)/math.sqrt(d); Vc=M['muv']; P=Kc.shape[0]
        return Kc.to(dt),beta.to(dt),Vc.to(dt),list(range(P))

# ---------------- head-batched version (same math, same RNG stream as seed-0 per head) ----------------
@torch.no_grad()
def kmeans_batched(K,wt,P,iters=12,seed=0):
    """K (H,T,d) wt (H,T). torch.multinomial(p,1,generator) == argmax(p/Exp(1)) with T exponentials drawn from the generator; the original reseeds per head with the same seed,
    so every head sees the identical exponential stream -> draw once per step and share across heads (bit-equivalent selection rule)."""
    H,T,d=K.shape; dev=K.device; g=torch.Generator(device=dev).manual_seed(seed); wt=wt/wt.sum(1,keepdim=True)
    ar=torch.arange(H,device=dev); idx=torch.empty(H,P,dtype=torch.long,device=dev); q=torch.empty(T,device=dev)
    q.exponential_(1,generator=g); j=(wt/q).argmax(1); idx[:,0]=j; d2=((K-K[ar,j][:,None])**2).sum(2); uni=torch.full_like(wt,1.0/T)
    for i in range(1,P):
        p=d2*wt; s=p.sum(1,keepdim=True); p=torch.where(s>0,p/s.clamp_min(1e-38),uni)
        q.exponential_(1,generator=g); j=(p/q).argmax(1); idx[:,i]=j; d2=torch.minimum(d2,((K-K[ar,j][:,None])**2).sum(2))
    C=K[ar[:,None],idx].clone()
    for _ in range(iters):
        a=torch.cdist(K,C).argmin(2); off=(a+ar[:,None]*P).reshape(-1)
        m=torch.zeros(H*P,device=dev).index_add_(0,off,wt.reshape(-1)).view(H,P); S=torch.zeros(H*P,d,device=dev).index_add_(0,off,(K*wt[:,:,None]).reshape(-1,d)).view(H,P,d)
        C=torch.where(m[:,:,None]>0,S/m.clamp_min(1e-30)[:,:,None],C)
    return torch.cdist(K,C).argmin(2)
def _solve_ridge(G,rhs):
    L,info=torch.linalg.cholesky_ex(G)   # G is SPD (ridge-regularised Gram matrix): same solution as LU solve, ~4x faster
    if bool((info!=0).any()): return torch.linalg.solve(G,rhs)
    return torch.cholesky_solve(rhs,L)
@torch.no_grad()
def refit_mass_b(a,muk,x0,Qf,Kf,lo=0.05,hi=20.0,ridge=1e-3,lzf=None):
    H,P,d=muk.shape; sd=math.sqrt(d)
    if lzf is None: lzf=torch.logsumexp(Qf@Kf.transpose(1,2)/sd,2)
    l=a[:,None,:]+((Qf-x0[:,None])@muk.transpose(1,2))/sd; X=torch.exp((l-lzf[:,:,None]).clamp(max=30.0)); n=X.shape[1]
    G0=X.transpose(1,2)@X; ones=torch.ones(H,n,1,device=X.device); XtY=X.transpose(1,2)@ones   # (H,P,1)
    w=torch.ones(H,P,device=X.device); free=torch.ones(H,P,dtype=torch.bool,device=X.device); active=torch.ones(H,dtype=torch.bool,device=X.device); eye=torch.eye(P,device=X.device)
    for _ in range(3):
        nf=free.sum(1); active=active&(nf>0)
        if not active.any(): break
        fm=free.float(); wfix=w*(~free).float()
        # r = y - X[:,~free]@w[~free]; rhs = Xf^T r
        rhs=(XtY[:,:,0]-(G0@wfix[:,:,None])[:,:,0])*fm
        dm=(G0.diagonal(dim1=1,dim2=2)*fm).sum(1)/nf.clamp_min(1).float(); rid=(ridge*dm+1e-12)
        Gm=G0*fm[:,:,None]*fm[:,None,:]+rid[:,None,None]*eye*fm[:,:,None]+(1-fm)[:,:,None]*eye
        wf=_solve_ridge(Gm,rhs[:,:,None])[:,:,0]
        fin=torch.isfinite(wf).all(1)&active
        w=torch.where(fin[:,None]&free,wf,w); w=torch.where(fin[:,None],w.clamp(lo,hi),w)   # non-finite heads: original breaks before assigning (we'd have to fall back)
        newfree=(w>lo+1e-6)&(w<hi-1e-6); free=torch.where(fin[:,None],newfree,free); active=fin&(free.sum(1)>0)
        bad=(~fin)
        if bad.any(): raise FloatingPointError('non-finite NNLS solve; use per-head fallback')
    return a+torch.log(w)
class BatchedFastCentroidMerge:
    def __init__(self,kmeans_iters=12,seed=0,**kw): self.it,self.seed=kmeans_iters,seed
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; sd=math.sqrt(d); dev=K.device
        x0=Qf.mean(1); S=Qf@Kf.transpose(1,2)/sd; lzf=torch.logsumexp(S,2); Pf=torch.softmax(S,2); del S; mass=Pf.mean(1); wt=0.9*mass+0.1/T
        asg=kmeans_batched(Kf,wt,t,iters=self.it,seed=self.seed); ar=torch.arange(H,device=dev)
        cnt=torch.zeros(H,t,device=dev).scatter_add_(1,asg,torch.ones(H,T,device=dev))
        nonempty=(cnt>0).all(1)
        if not bool(nonempty.all()):   # rare: fall back to the exact original per-head code for this layer
            from cen_algo import CentroidMergeCompaction
            o=CentroidMergeCompaction(kmeans_iters=self.it,seed=self.seed); outs=[o.compute_compacted_cache(K[h],V[h],queries[h],t) for h in range(H)]
            P=max(len(x[3]) for x in outs); C1=torch.zeros(H,P,d,dtype=dt,device=dev); b=torch.full((H,P),float('-inf'),dtype=dt,device=dev); C2=torch.zeros(H,P,d,dtype=dt,device=dev)
            for h,x in enumerate(outs): n=x[0].shape[0]; C1[h,:n]=x[0]; b[h,:n]=x[1]; C2[h,:n]=x[2]
            return C1,b,C2,torch.arange(P,device=dev)[None].expand(H,P)
        # build (order 0)
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        muk=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d); muv=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Vf*om[:,:,None]).reshape(-1,d)).view(H,t,d)
        a=refit_mass_b(a,muk,x0,Qf,Kf,lzf=lzf)
        # refit values
        O=Pf@Vf; del Pf; l=a[:,None,:]+((Qf-x0[:,None])@muk.transpose(1,2))/sd; p=torch.softmax(l,2)
        G=p.transpose(1,2)@p; G=G+(1e-3*G.diagonal(dim1=1,dim2=2).mean(1))[:,None,None]*torch.eye(t,device=dev); muv=_solve_ridge(G,p.transpose(1,2)@O)
        beta=a-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),muv.to(dt),torch.arange(t,device=dev)[None].expand(H,t)
def patch_wrapper():
    from compaction.compaction_methods.per_layer_head import PerLayerHeadCompaction as W
    old=W._get_batched_algorithm_map
    def m(self):
        r=old(self); r[FastCentroidMerge]=BatchedFastCentroidMerge; return r
    W._get_batched_algorithm_map=m
patch_wrapper_done=False
ALGOS_BATCHED={'fast_cen_b':(FastCentroidMerge,dict(use_batched=True,use_per_layer_batching=True))}
