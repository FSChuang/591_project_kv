"""Shared helpers (new code; imports the original NABC pilot read-only)."""
import sys,os,glob,math,time,torch
R_=os.path.expanduser('~/attncompress/research_direction_review')
for p in (R_+'/fast_sm_normalized_bias_pilot/code',R_+'/fast_sm_parallel_method_pilot/common'): sys.path.insert(0,p)
for p in (R_+'/method_design_sprint/mctc_revision/engineering_smoke_test/vendor/compaction',R_+'/fast_softmax_centroid_integration/trackB/code',R_+'/fast_sm_overnight_development/trackC/code',R_+'/centroid_improvement_sprint/trackA/code',R_+'/kv_algorithm_tournament/official_validation',R_+'/fast_sm_key_construction_improvement/trackA/code'): sys.path.insert(0,p)
import fast_sm_opt as O, nabc as N
DUMPS={'4b':R_+'/fast_sm_strong_baseline_validation/eff/dumps','1.7b':R_+'/fast_sm_fair_batched_am_validation/eff/dumps'}
def load_layer(model,doc,li):
    fs=sorted(glob.glob(f'{DUMPS[model]}/{doc}/h*.pt'))[li*8:(li+1)*8]; ds=[torch.load(f) for f in fs]
    return [torch.stack([d[k] for d in ds]).cuda().float() for k in 'KVQ'],int(ds[0]['t'])
class FixedKeys:
    """context manager: freeze the k-means assignment so that arms share keys (as the pilot did)."""
    def __init__(self,asg): self.asg=asg
    def __enter__(self): self.orig=O.kmeans_fused; a=self.asg; O.kmeans_fused=lambda Kf,wt,P,iters=12,seed=0,_a=a:_a.clone(); return self
    def __exit__(self,*a): O.kmeans_fused=self.orig
def get_asg(K,V,Q,t):
    orig=O.kmeans_fused; hold={}
    def km(*a,**k): r=orig(*a,**k); hold['a']=r.clone(); return r
    O.kmeans_fused=km
    try: O.BatchedFastSMOpt().compute_compacted_cache_batched(K,V,Q,t)
    finally: O.kmeans_fused=orig
    return hold['a']
def timed(fn):
    torch.cuda.synchronize(); a0=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter(); r=fn(); torch.cuda.synchronize()
    return r,time.perf_counter()-t0,(torch.cuda.max_memory_allocated()-a0)/2**20,(torch.cuda.max_memory_reserved())/2**20
