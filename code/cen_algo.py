"""Centroid-merge compaction as an official-interface CompactionAlgorithm (registered at run time; vendor untouched).
Same recipe as kv_algorithm_tournament Worker A order-0 / D's e2e3.centroid: mass-weighted k-means centroid keys, centre absorbed in beta, AM-style mass NNLS refit (bounds [0.05,20]), ridge value refit, all on the SAME calibration queries the official AM receives.
Outputs bf16 like the official class (beta stored in K.dtype). Returned size = t (padded with beta=-inf like per_layer_head does when fewer clusters exist)."""
import sys,os,math,torch
sys.path.insert(0,os.path.expanduser('~/attncompress/research_direction_review/kv_algorithm_tournament/workers/A_moment')); import packet as PK
from compaction.algorithms.base import CompactionAlgorithm
class CentroidMergeCompaction(CompactionAlgorithm):
    def __init__(self,mass_weight=True,refit_mass=True,refit_values=True,kmeans_iters=12,seed=0,**kw):
        self.mw,self.rm,self.rv,self.it,self.seed=mass_weight,refit_mass,refit_values,kmeans_iters,seed
    def name(self): return "CentroidMerge"
    @torch.no_grad()
    def compute_compacted_cache(self,K,V,queries,t,attention_bias=None):
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); d=Kf.shape[1]; T=Kf.shape[0]
        x0=Qf.mean(0)
        if self.mw: mass=torch.softmax(Qf@Kf.T/math.sqrt(d),1).mean(0); wt=0.9*mass+0.1/T
        else: wt=torch.full((T,),1.0/T,device=Kf.device)
        asg=PK.kmeans(Kf,wt,t,iters=self.it,seed=self.seed); M=PK.build(Kf,Vf,x0,asg,0)
        if self.rm: M=PK.refit_mass(M,Qf,Kf)
        if self.rv: M=PK.refit_values(M,Qf,Kf,Vf)
        Kc=M['muk']; beta=M['a']-(Kc@x0)/math.sqrt(d); Vc=M['muv']; P=Kc.shape[0]
        return Kc.to(dt),beta.to(dt),Vc.to(dt),list(range(P))
def register():
    import compaction.algorithms as A; A.ALGORITHM_REGISTRY['centroid_merge']=CentroidMergeCompaction
