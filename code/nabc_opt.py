"""BatchedFastSMNABCOptimized: SAME math as the original NABC (nabc.py, read-only import) -- same objective, same IPF fixed-point update, same weighting (uniform 1/n), same gauge
(beta mean-0 during iterations; final gauge_align to mean_q lz), same stopping rule (per head max_j|a_j-c_j|<=1e-6, a,c as float64 marginals; cap 300; converged heads freeze),
same safeguards (floor 1e-30 on a,c in log ratio; |beta|<=80 clamp after recentring). Only the arithmetic organisation changes (see implementation.md):
 O1 cache once E_qj=exp(S_qj-m_q) (m_q row max of the fixed logits S) -> softmax(S+beta)_qj = E_qj u_j / sum_j E_qj u_j,  u=exp(beta-max beta):
    per-iteration marginal a_j = u_j * sum_q E_qj / den_q,  den = E u   (two batched GEMVs on the cached E; no exp / softmax / (H,n,t) temporaries per iteration; no S[act] gather copy)
 O2 pi (original-attention cluster fractions) never materialised: only its mean c is accumulated (float64) chunk by chunk inside P2 (identical per-element values, row renormalised exactly as the original)
 O3 convergence bookkeeping on device (converged heads frozen by masks, iteration counters on device); host sync only every `check_every` iterations; semantics identical
 O4 heads processed in groups (impl. param) to cap E memory; heads are independent in the objective.
 Guard (exactness over speed): if any den < 1e-30 or non-finite (E underflow regime) the head group is re-solved with the reference stable softmax path (recompute S), recorded in stats."""
import sys,os,math,time,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from fast_cen import _solve_ridge
from fast_sm_chunked import nnls_from_stats,_lm_chunk
from fast_sm_cen import FastSMCentroidMerge
from fast_sm_opt import lse_exp_
F64=torch.float64
ACC_BLK=int(os.environ.get('NABC_ACC_BLK','4096'))
def _marginal_from_E(E,beta,blk=None):
    """returns a (G,t) float64 marginal (mean over q), den (G,n,1) fp32, bmax (G,1).
    g_j = sum_q E_qj/den_q is accumulated as fp32 GEMV partial sums over row blocks of `blk` rows (blk<=0: single GEMV), blocks summed in float64 (precision parity with the original float64 accumulation of per-chunk sums)."""
    blk=blk or ACC_BLK; G,n,t=E.shape
    bmax=beta.amax(1,keepdim=True); u=torch.exp(beta-bmax)
    den=torch.bmm(E,u[:,:,None]); r=den.reciprocal()
    if 0<blk<n:
        nb=(n+blk-1)//blk; parts=torch.empty(nb,G,1,t,device=E.device,dtype=E.dtype)
        for k,i in enumerate(range(0,n,blk)): torch.bmm(r[:,i:i+blk].transpose(1,2),E[:,i:i+blk],out=parts[k])
        g=parts.sum(0,dtype=F64)[:,0]
    else: g=torch.bmm(r.transpose(1,2),E)[:,0].to(F64)
    return u.to(F64)*g/n,den,bmax
def ipf_E(E,m,c,beta0,max_iter=300,tol=1e-6,floor=1e-30,bclamp=80.0,check_every=4):
    """E (G,n,t) fp32 cached exp(S-m), m (G,n) row max of S, c (G,t) float64 target marginal. Returns beta (mean-0 gauge, fp32), lse (G,n) of S+beta, info dict (device tensors), bad flag."""
    G,n,t=E.shape; dev=E.device; dt=E.dtype
    beta=beta0.clone().to(dt); beta-=beta.mean(1,keepdim=True)
    iters=torch.zeros(G,dtype=torch.long,device=dev); conv=torch.zeros(G,dtype=torch.bool,device=dev); nclamp=torch.zeros(G,dtype=torch.long,device=dev); dmin=torch.full((),float('inf'),device=dev,dtype=dt)
    lc=torch.log(c.clamp_min(floor))
    for it in range(max_iter+1):
        a,den,_=_marginal_from_E(E,beta)
        dmin=torch.minimum(dmin,den.amin())
        err=(a-c).abs().amax(1); done=(err<=tol)&~conv
        iters.masked_fill_(~conv,it); conv=conv|done
        if it==max_iter: break
        upd=~conv
        step=(lc-torch.log(a.clamp_min(floor))).to(dt); nb=beta+step; nb-=nb.mean(1,keepdim=True); cl=nb.abs()>bclamp
        nclamp+=torch.where(upd,cl.sum(1),torch.zeros_like(nclamp)); beta=torch.where(upd[:,None],nb.clamp(-bclamp,bclamp),beta)
        if (it+1)%check_every==0 and bool(conv.all()): break      # one host sync per check_every iterations
    a,den,bmax=_marginal_from_E(E,beta); dmin=torch.minimum(dmin,den.amin()); bad=~(dmin>=1e-30)|(~torch.isfinite(a).all())     # NaN-safe: NaN den -> bad
    err=(a-c).abs().amax(1); sel=c>1e-3; rel=torch.where(sel,(a/c.clamp_min(1e-300)-1).abs(),torch.zeros_like(c)).amax(1)
    lse=m+bmax+torch.log(den[:,:,0])
    return beta,lse,dict(iters=iters,conv=conv,nclamp=nclamp,err=err,rel=rel,nbelow=(c<floor).sum(1)),bad
def ipf_ref_c(S,c,beta0,max_iter=300,tol=1e-6,floor=1e-30,bclamp=80.0):
    """exact stable reference path (copy of N.nabc_ipf loop with c given) used only by the underflow guard. returns beta, info device dict"""
    beta,info=None,None
    H=S.shape[0]; dev=S.device; dt=S.dtype; beta=beta0.clone().to(dt); beta-=beta.mean(1,keepdim=True)
    iters=torch.zeros(H,dtype=torch.long,device=dev); conv=torch.zeros(H,dtype=torch.bool,device=dev); nclamp=torch.zeros(H,dtype=torch.long,device=dev); lc=torch.log(c.clamp_min(floor))
    for it in range(max_iter+1):
        act=(~conv).nonzero()[:,0]
        if act.numel()==0: break
        a=N.marginal(S[act],beta[act]); err=(a-c[act]).abs().max(1).values; done=err<=tol; conv[act[done]]=True; iters[act]=it
        if it==max_iter: break
        keep=~done
        if keep.any():
            ai=act[keep]; step=(lc[ai]-torch.log(a[keep].clamp_min(floor))).to(dt); nb=beta[ai]+step; nb-=nb.mean(1,keepdim=True); cl=nb.abs()>bclamp; nclamp[ai]+=cl.sum(1); beta[ai]=nb.clamp(-bclamp,bclamp)
    a=N.marginal(S,beta); err=(a-c).abs().max(1).values; sel=c>1e-3; rel=torch.where(sel,(a/c.clamp_min(1e-300)-1).abs(),torch.zeros_like(c)).max(1).values
    return beta,N.lse_rows(S,beta),dict(iters=iters,conv=conv,nclamp=nclamp,err=err,rel=rel,nbelow=(c<floor).sum(1))

class BatchedFastSMNABCOptimized(N.BatchedFastSMNABC):
    """mode 'nabc' (default, production) | 'record' (same, additionally fills self.diag). Parameters: head_group (heads per E block, 0=auto from max_e_mib), check_every, max_e_mib."""
    def __init__(self,mode='nabc',max_iter=300,tol=1e-6,head_group=0,check_every=4,max_e_mib=160,**kw):
        super().__init__(mode=mode,max_iter=max_iter,tol=tol,**kw); self.head_group=head_group; self.check_every=check_every; self.max_e_mib=max_e_mib
    @torch.no_grad()
    def compute_compacted_cache_batched(self,K,V,queries,t):
        self.stats={}
        tm=time.perf_counter; sy=torch.cuda.synchronize
        dt=K.dtype; Kf,Vf,Qf=K.float(),V.float(),queries.float(); H,T,d=Kf.shape; n=Qf.shape[1]; sd=math.sqrt(d); isd=1.0/sd; dev=K.device; c=self.chunk; sl=[(i,min(i+c,n)) for i in range(0,n,c)]; c1=self.c1; sl1=[(i,min(i+c1,n)) for i in range(0,n,c1)]
        sl2=[(i,min(i+self.sc,n)) for i in range(0,n,self.sc)]
        x0=Qf.mean(1); sy(); T0=tm()
        # ---- P1..P2: verbatim parent copy (same as original NABC module); pi is accumulated into its mean instead of stored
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
            self.stats['empty_cluster_fallback']=1; return super(N.BatchedFastSMNABC,self).compute_compacted_cache_batched(K,V,queries,t)
        sy(); T1=tm()
        s0=(Kf@x0[:,:,None])[:,:,0]/sd; mx=torch.full((H,t),-1e30,device=dev).scatter_reduce(1,asg,s0,'amax'); e=torch.exp(s0-mx.gather(1,asg))
        Zc=torch.zeros(H,t,device=dev).scatter_add_(1,asg,e); a0=torch.log(Zc)+mx; om=e/Zc.gather(1,asg); off=(asg+ar[:,None]*t).reshape(-1)
        k0=torch.zeros(H*t,d,device=dev).index_add_(0,off,(Kf*om[:,:,None]).reshape(-1,d)).view(H,t,d); del e,om,s0
        idx=asg[:,:,None]; w=1.0/n
        D_sumsq=torch.zeros(H,d,d,device=dev); rhs=torch.zeros(H,d,t,device=dev); sumFm=torch.zeros(H,t,device=dev); sumD=torch.zeros(H,d,device=dev); k0T=k0.transpose(1,2)
        cacc=torch.zeros(H,t,dtype=F64,device=dev)
        PSTAGE=max(c,(2048//c)*c); Pst=torch.empty(H,PSTAGE,t,device=dev); pf=0
        def flush():       # row-renormalise (exactly as the original Pi/=Pi.sum(2)) and accumulate the float64 column sums of the staged pi rows
            nonlocal pf
            if pf: X=Pst[:,:pf]; X/=X.sum(2,keepdim=True); cacc.add_(X.sum(1,dtype=F64)); pf=0
        zmin=torch.full((),float('inf'),device=dev); Stbuf=torch.empty(H,T,c,device=dev) if O.P2_FUSED else None
        for i,j in sl:
            cc=j-i; Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]
            if O.P2_FUSED:
                St=Stbuf if cc==c else torch.empty(H,T,cc,device=dev); torch.baddbmm(St,Kf,Qc.transpose(1,2),beta=0,alpha=isd,out=St)
                Z=O.p2_logmass(St,lzf[:,i:j].contiguous(),asg,t); zmin=torch.minimum(zmin,Z.min()); Fm=(torch.log(Z)+lzf[:,i:j].contiguous()[:,None,:]).transpose(1,2).contiguous(); del Z
            else: Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
            torch.exp(Fm-lzf[:,i:j,None],out=Pst[:,pf:pf+cc]); pf+=cc
            if pf+c>PSTAGE or j==n: flush()
            D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1)
            Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        del Stbuf
        if O.P2_FUSED and bool(zmin<1e-36):
            self.stats['p2_fallback']=self.stats.get('p2_fallback',0)+1
            D_sumsq.zero_(); rhs.zero_(); sumFm.zero_(); sumD.zero_(); cacc.zero_(); pf=0
            for i,j in sl:
                Qc=Qf[:,i:j]; Dc=Qc-x0[:,None]; Fm=_lm_chunk(Qc,Kf,asg,t,idx,sd)
                torch.exp(Fm-lzf[:,i:j,None],out=Pst[:,pf:pf+(j-i)]); pf+=j-i
                if pf+c>PSTAGE or j==n: flush()
                D_sumsq+=Dc.transpose(1,2)@Dc; sumD+=Dc.sum(1); sumFm+=Fm.sum(1); Fm-=a0[:,None,:]; Fm-=(Dc@k0T)/sd; rhs+=Dc.transpose(1,2)@Fm; del Fm,Dc
        flush(); ctar=cacc/n; del Pst
        Sig=D_sumsq*w/d; rhs=rhs*w/sd; lamabs=self.lam*Sig.diagonal(dim1=1,dim2=2).mean(1)+1e-12
        G=Sig+lamabs[:,None,None]*torch.eye(d,device=dev); kt=k0+_solve_ridge(G,rhs).transpose(1,2)
        b=(sumFm-(kt@sumD[:,:,None])[:,:,0]/sd)*w; a=b; muk=kt
        KM=muk.transpose(1,2); sy(); T2=tm()
        # ---- P3: NABC bias (optimized organisation)
        sy(); t0=tm()
        gs=self.head_group or max(1,min(H,int(self.max_e_mib*2**20//(n*t*4))))
        betas=[];lses=[];infos=[];nfb=0
        for h0 in range(0,H,gs):
            h1=min(H,h0+gs); G_=h1-h0; Eb=torch.empty(G_,n,t,device=dev); mb=torch.empty(G_,n,device=dev); Qg=Qf[h0:h1]; x0g=x0[h0:h1,None]; KMg=KM[h0:h1]
            for i,j in sl2:
                Sc=((Qg[:,i:j]-x0g)@KMg)/sd; m_=Sc.amax(2); mb[:,i:j]=m_; Eb[:,i:j]=torch.exp(Sc.sub_(m_[:,:,None]))
                del Sc
            beta,lse,info,bad=ipf_E(Eb,mb,ctar[h0:h1],a[h0:h1],self.max_iter,self.tol,check_every=self.check_every)
            if bool(bad):                       # guard: exact stable path for this head group
                nfb+=1; del Eb; Sg=torch.empty(G_,n,t,device=dev)
                for i,j in sl2: Sg[:,i:j]=((Qg[:,i:j]-x0g)@KMg)/sd
                beta,lse,info=ipf_ref_c(Sg,ctar[h0:h1],a[h0:h1],self.max_iter,self.tol); del Sg
            else: del Eb
            betas.append(beta); lses.append(lse); infos.append(info)
        bet=torch.cat(betas); lse=torch.cat(lses)
        dsh=(lzf.double()-lse.double()).mean(1); aB=bet+dsh[:,None].to(bet.dtype)          # gauge_align (same formula as N.gauge_align)
        cat=lambda k:torch.cat([i[k] for i in infos])
        sy(); tB=tm()-t0
        it_=cat('iters').tolist(); cv=cat('conv').tolist()
        self.stats['nabc']=dict(iters=it_,converged=cv,n_failed=int(sum(1 for x in cv if not x)),final_marg_max_abs=cat('err').tolist(),final_marg_max_rel_c_gt_1e3=cat('rel').tolist(),n_slots_c_below_floor=cat('nbelow').tolist(),n_beta_clamped=cat('nclamp').tolist(),guard_fallback_groups=nfb,head_group=gs)
        # ---- P4 (parent ridge value fit, verbatim code via _p4)
        sy(); t0=tm(); VB=self._p4(aB,Qf,x0,KM,Ov,sl2,sd,t); sy(); T4=tm()-t0
        self.stats.update(t_p12_s=T2-T0,t_p1_kmeans_s=T1-T0,t_p3_nabc_s=tB,t_p4_s=T4,finite=True)
        if self.mode=='record':
            self.diag.update(muk=muk.clone(),a_ridge=a.clone(),aB=aB.clone(),VB=VB.clone(),asg=asg.clone(),lzf_cal=lzf.clone(),c=ctar.clone(),Ov=Ov)
            self.stats['finite']=bool(all(torch.isfinite(x).all() for x in (muk,aB,VB)))
        beta=aB-(muk@x0[:,:,None])[:,:,0]/sd
        return muk.to(dt),beta.to(dt),VB.to(dt),torch.arange(t,device=dev)[None].expand(H,t)
