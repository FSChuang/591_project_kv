"""Softmax-aware synthetic keys. Same pipeline as cen_algo.CentroidMergeCompaction (weighted k-means assignment, NNLS mass refit, ridge value refit)
but the centroid key k_j^(0) (first-order cumulant of cluster log-mass at query centre x0) is replaced by k~_j fit to the cluster log-mass
  f_j(q)=logsumexp_{i in C_j}(q.k_i/sqrt d [+ bias_i]) over the calibration queries:  min_{k,b} sum_q (f_j(q)-b-(q-x0).k/sqrt d)^2 + lam*||k-k0||^2 (intercept unregularised).
Closed form: with delta=q-x0 (centred -> intercept decouples), k~=k0+(Sigma/d + lam I)^-1 (1/n)sum delta r/sqrt d, r=f-a_0-delta.k0/sqrt d (a_0 = log-mass at x0 as in centroid).
b = mean_q(f - delta.k~/sqrt d). Then PK.refit_mass (NNLS) is run on the new keys exactly as baseline (b serves as init of a_c; NNLS multiplies by w in [0.05,20]), then ridge value refit.
lam is relative to mean eigenvalue of Sigma/d. rho caps displacement ||k~-k0||<=rho*||k0||."""
import sys,os,math,torch
sys.path.insert(0,os.path.expanduser('~/attncompress/research_direction_review/kv_algorithm_tournament/workers/A_moment')); import packet as PK
from compaction.algorithms.base import CompactionAlgorithm
STATS=[]
@torch.no_grad()
def cluster_logmass(Q,K,asg_i,P,bias=None,chunk=1024):
    d=K.shape[1]; out=[]
    for i in range(0,len(Q),chunk):
        S=(Q[i:i+chunk]@K.T)/math.sqrt(d)
        if bias is not None: S=S+bias[None,:]
        St=S.T.contiguous(); mx=torch.full((P,St.shape[1]),-1e30,device=K.device).scatter_reduce(0,asg_i[:,None].expand_as(St),St,'amax')
        e=torch.exp(St-mx[asg_i]); Z=torch.zeros(P,St.shape[1],device=K.device).index_add_(0,asg_i,e); out.append((torch.log(Z)+mx).T)
    return torch.cat(out)   # (n,P)
@torch.no_grad()
def fit_keys(Qf,Kf,asg_i,k0,a0,x0,P,lam=0.1,rho=None,bias=None,qw=None):
    d=Kf.shape[1]; sd=math.sqrt(d); D=Qf-x0[None,:]; F=cluster_logmass(Qf,Kf,asg_i,P,bias)
    w=torch.ones(len(Qf),device=Kf.device) if qw is None else qw; w=w/w.sum()
    Sig=(D*w[:,None]).T@D/d; lamabs=lam*Sig.diagonal().mean()+1e-12
    R=F-a0[None,:]-(D@k0.T)/sd                          # residual of first-order model (n,P)
    rhs=(D*w[:,None]).T@R/sd                             # (d,P)
    dk=torch.linalg.solve(Sig+lamabs*torch.eye(d,device=Kf.device),rhs).T   # (P,d)
    if rho is not None:
        sc=(rho*k0.norm(dim=1)/dk.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0); dk=dk*sc[:,None]
    kt=k0+dk; b=((F-(D@kt.T)/sd)*w[:,None]).sum(0)
    return kt,b,F
@torch.no_grad()
def fit_keys_mw(Qf,Kf,asg_i,k0,a0,x0,P,lam=0.1,rho=None,bias=None,eps=0.02,chunk=2048):
    """Refinement: per-cluster query weights w_qj ∝ p_j(q)+eps*mean (cluster's share of full attention mass at q), so log-mass accuracy is
    spent where the cluster actually carries attention. Per-cluster weighted ridge (batched d x d solves). Intercept: weighted mean residual."""
    d=Kf.shape[1]; sd=math.sqrt(d); n=len(Qf); D=Qf-x0[None,:]; F=cluster_logmass(Qf,Kf,asg_i,P,bias)
    lzf=torch.logsumexp(Qf@Kf.T/sd if bias is None else Qf@Kf.T/sd+bias[None,:],1); Pj=torch.exp(F-lzf[:,None])        # (n,P) mass share
    W=Pj+eps*Pj.mean(0,keepdim=True).clamp_min(1e-12); W=W/W.sum(0,keepdim=True)                                       # per-cluster normalised weights
    Sig=torch.zeros(P,d,d,device=Kf.device); R=F-a0[None,:]-(D@k0.T)/sd; rhs=torch.zeros(P,d,device=Kf.device)
    for i in range(0,n,chunk):
        Dc=D[i:i+chunk]; Wc=W[i:i+chunk]; DD=(Dc[:,:,None]*Dc[:,None,:]).reshape(len(Dc),-1)
        Sig+=(Wc.T@DD).reshape(P,d,d)/d; rhs+=(Wc*R[i:i+chunk]).T@Dc/sd
    # weighted-centre: intercept decoupling needs weighted-centred D; approximate by fitting intercept after (small bias), keep simple
    lamabs=lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
    dk=torch.linalg.solve(Sig+lamabs[:,None,None]*torch.eye(d,device=Kf.device)[None],rhs[:,:,None])[:,:,0]
    if rho is not None: sc=(rho*k0.norm(dim=1)/dk.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0); dk=dk*sc[:,None]
    kt=k0+dk; b=((F-(D@kt.T)/sd)*W).sum(0); return kt,b,F
class SoftmaxKeyCompaction(CompactionAlgorithm):
    def __init__(self,lam=0.1,rho=None,kmeans_iters=12,seed=0,qweight=False,**kw): self.lam,self.rho,self.it,self.seed,self.qweight=lam,rho,kmeans_iters,seed,qweight
    def name(self): return "SoftmaxKeyCentroid"
    @torch.no_grad()
    def compute_compacted_cache(self,K,V,queries,t,attention_bias=None):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); d=Kf.shape[1]; T=Kf.shape[0]; x0=Qf.mean(0)
        mass=torch.softmax(Qf@Kf.T/math.sqrt(d),1).mean(0); wt=0.9*mass+0.1/T
        asg=PK.kmeans(Kf,wt,t,iters=self.it,seed=self.seed); M=PK.build(Kf,Vf,x0,asg,0)
        ids=torch.unique(asg); P=len(ids); remap=torch.full((int(asg.max())+1,),-1,device=Kf.device,dtype=torch.long); remap[ids]=torch.arange(P,device=Kf.device); ai=remap[asg]
        k0=M['muk']; bias=None if attention_bias is None else attention_bias.float().reshape(-1)[:T]
        qw=None
        kt,b,_=(fit_keys_mw(Qf,Kf,ai,k0,M['a'],x0,P,self.lam,self.rho,bias) if self.qweight else fit_keys(Qf,Kf,ai,k0,M['a'],x0,P,self.lam,self.rho,bias,qw))
        # PK convention: logmass(q)=a+(q-x0).muk/sqrt d ; fit b is exactly that intercept
        M['muk']=kt; M['a']=b
        M=PK.refit_mass(M,Qf,Kf); M=PK.refit_values(M,Qf,Kf,Vf)
        Kc=M['muk']; beta=M['a']-(Kc@x0)/math.sqrt(d); Vc=M['muv']
        return Kc.to(dt),beta.to(dt),Vc.to(dt),list(range(P))
