"""Integration entry point: BatchedFastSMNABC(nabc=True|False, nabc_solver='optimized'|'reference').
  nabc=False                         -> frozen BatchedFastSMOpt.compute_compacted_cache_batched (parent, unmodified, called unbound)
  nabc=True, nabc_solver='optimized' -> BatchedFastSMNABCOptimized (efficiency sprint)  [DEFAULT when NABC enabled]
  nabc=True, nabc_solver='reference' -> original NABC pilot module (nabc.BatchedFastSMNABC, mode='nabc'), numerical reference only
No pipeline is duplicated: every branch executes an existing implementation. This class only dispatches and records which path ran
(stats['integration'], class-level CALLS counters). Frozen/original code is imported read-only."""
import sys,os
R_=os.path.expanduser('~/attncompress/research_direction_review')
for p in (R_+'/fast_sm_nabc_efficiency/code',):
    if p not in sys.path: sys.path.insert(0,p)
from common import *       # puts original NABC pilot + frozen baseline dirs on sys.path (as the efficiency sprint did)
import nabc as N, nabc_opt as NO, fast_sm_opt as O
SOLVERS=('optimized','reference')
class BatchedFastSMNABC(NO.BatchedFastSMNABCOptimized):
    NABC_DEFAULT=True; SOLVER_DEFAULT='optimized'
    CALLS={'baseline':0,'optimized':0,'reference':0}
    def __init__(self,nabc=None,nabc_solver=None,**kw):
        nabc=self.NABC_DEFAULT if nabc is None else nabc; nabc_solver=self.SOLVER_DEFAULT if nabc_solver is None else nabc_solver
        if nabc_solver not in SOLVERS: raise ValueError(f'nabc_solver must be one of {SOLVERS}, got {nabc_solver!r}')
        kw.pop('mode',None); super().__init__(mode='nabc',**kw); self.nabc=bool(nabc); self.nabc_solver=nabc_solver
    def path(self): return 'baseline' if not self.nabc else self.nabc_solver
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        p=self.path(); BatchedFastSMNABC.CALLS[p]+=1
        if p=='baseline': r=O.BatchedFastSMOpt.compute_compacted_cache_batched(self,K,V,queries,t)
        elif p=='optimized': r=NO.BatchedFastSMNABCOptimized.compute_compacted_cache_batched(self,K,V,queries,t)
        else: r=N.BatchedFastSMNABC.compute_compacted_cache_batched(self,K,V,queries,t)
        self.stats['integration']=dict(path=p,nabc=self.nabc,nabc_solver=self.nabc_solver); return r
class NabcOptimized(BatchedFastSMNABC): pass                                     # production default
class NabcReference(BatchedFastSMNABC): SOLVER_DEFAULT='reference'               # numerical reference
class NabcOff(BatchedFastSMNABC): NABC_DEFAULT=False                             # == frozen BatchedFastSMOpt
