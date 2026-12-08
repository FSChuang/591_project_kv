"""Fast + Softmax-aware centroid. Per-head fallback = original SoftmaxKeyCompaction (exact). Batched path = Fast's batched k-means/NNLS/ridge
+ batched version of softmax_key_algo.fit_keys (lam=0.1, no rho, uniform query weights, intercept centred)."""
import sys,os,math,torch
A=os.path.expanduser('~/attncompress/research_direction_review/centroid_improvement_sprint')
sys.path.insert(0,A+'/trackA/code'); sys.path.insert(0,A+'/trackB/code')
sys.path.insert(0,os.path.expanduser('~/attncompress/research_direction_review/kv_algorithm_tournament/official_validation'))
import fast_cen as F
from fast_cen import kmeans_batched,refit_mass_b,_solve_ridge
from softmax_key_algo import SoftmaxKeyCompaction
class FastSMCentroidMerge(SoftmaxKeyCompaction):
    def name(self): return "FastSMCentroid"
@torch.no_grad()
def cluster_logmass_b(Q,K,asg,P,chunk=512):
    """Q (H,n,d) K (H,T,d) asg (H,T) -> (H,n,P); same arithmetic as cluster_logmass, head-batched."""
    H,T,d=K.shape; sd=math.sqrt(d); out=[]; idx=asg[:,:,None]
    for i in range(0,Q.shape[1],chunk):
        St=(K@Q[:,i:i+chunk].transpose(1,2))/sd; c=St.shape[2]; ix=idx.expand(H,T,c)
        mx=torch.full((H,P,c),-1e30,device=K.device).scatter_reduce(1,ix,St,'amax'); e=torch.exp(St-mx.gather(1,ix))
        Z=torch.zeros(H,P,c,device=K.device).scatter_add_(1,ix,e); out.append((torch.log(Z)+mx).transpose(1,2))
    return torch.cat(out,1)
@torch.no_grad()
def fit_keys_b(Qf,Kf,asg,k0,a0,x0,P,lam=0.1):
    H,n,d=Qf.shape; sd=math.sqrt(d); D=Qf-x0[:,None]; Fm=cluster_logmass_b(Qf,Kf,asg,P); w=1.0/n   # uniform w (original: ones/sum -> 1/n)
    Sig=(D.transpose(1,2)@D)*w/d; lamabs=lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
    R=Fm-a0[:,None,:]-(D@k0.transpose(1,2))/sd; rhs=(D.transpose(1,2)@R)*w/sd     # (H,d,P)
    G=Sig+lamabs[:,None,None]*torch.eye(d,device=Kf.device); dk=_solve_ridge(G,rhs).transpose(1,2)
    kt=k0+dk; b=((Fm-(D@kt.transpose(1,2))/sd)*w).sum(1); return kt,b
class BatchedFastSM:
    def __init__(self,lam=0.1,kmeans_iters=12,seed=0,**kw): self.lam,self.it,self.seed=lam,kmeans_iters,seed
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; sd=math.sqrt(d); dev=K.device
        x0=Qf.mean(1); S=Qf@Kf.transpose(1,2)/sd; lzf=torch.logsumexp(S,2); Pf=torch.softmax(S,2); del S; mass=Pf.mean(1); wt=0.9*mass+0.1/T
        asg=kmeans_batched(Kf,wt,t,iters=self.it,seed=self.seed); ar=torch.arange(H,device=dev)
        cnt=torch.zeros(H,t,device=dev).scatter_add_(1,asg,torch.ones(H,T,device=dev))
        if not bool((cnt>0).all()):
            o=FastSMCentroidMerge(lam=self.lam,kmeans_iters=self.it,seed=self.seed); outs=[o.compute_compacted_cache(K[h],V[h],queries[h],t) for h in range(H)]
            P=max(len(x[3]) for x in outs); C1=torch.zeros(H,P,d,dtype=dt,device=dev); b=torch.full((H,P),float('-inf'),dtype=dt,device=dev); C2=torch.zeros(H,P,d,dtype=dt,device=dev)
            for h,x in enumerate(outs): n=x[0].shape[0]; C1[h,:n]=x[0]; b[h,:n]=x[1]; C2[h,:n]=x[2]
            return C1,b,C2,torch.arange(P,device=dev)[None].expand(H,P)
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        muk=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d)
        muk,a=fit_keys_b(Qf,Kf,asg,muk,a,x0,t,self.lam)           # SM replaces centroid keys / log-mass init
        a=refit_mass_b(a,muk,x0,Qf,Kf,lzf=lzf)
        O=Pf@Vf; del Pf; l=a[:,None,:]+((Qf-x0[:,None])@muk.transpose(1,2))/sd; p=torch.softmax(l,2)
        G=p.transpose(1,2)@p; G=G+(1e-3*G.diagonal(dim1=1,dim2=2).mean(1))[:,None,None]*torch.eye(t,device=dev); muv=_solve_ridge(G,p.transpose(1,2)@O)
        beta=a-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),muv.to(dt),torch.arange(t,device=dev)[None].expand(H,t)
def patch_wrapper():
    from compaction.compaction_methods.per_layer_head import PerLayerHeadCompaction as W
    old=W._get_batched_algorithm_map
    def m(self):
        r=old(self); r[FastSMCentroidMerge]=BatchedFastSM; return r
    W._get_batched_algorithm_map=m
