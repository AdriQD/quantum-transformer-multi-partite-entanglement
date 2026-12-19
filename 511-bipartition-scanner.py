#!/usr/bin/env python3
import os,csv,gc,sys,time,resource
from pathlib import Path
from itertools import combinations
import numpy as np

RHO_FILE="DM10symmetric.npy"
RESULTS_FILE="511-bipartition-results.csv"
LOG_FILE="511-bipartition-scanner.log"
TOL=1e-10
RESUME=True
T0=time.perf_counter(); LOG=None

def rss():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS:"): return float(l.split()[1])/1024**2
    except: pass
    return None
def peak():
    x=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return x/(1024**3) if sys.platform=="darwin" else x/(1024**2)
def log(s):
    r=rss(); line=f"[{time.perf_counter()-T0:9.2f}s] {s} | RSS={r if r is not None else -1:.3f}GiB peak={peak():.3f}GiB"
    print(line,flush=True)
    if LOG:
        LOG.write(line+"\n"); LOG.flush()
        try: os.fsync(LOG.fileno())
        except: pass

def nq(d):
    n=int(round(np.log2(d)))
    if 2**n!=d: raise ValueError("dimension is not 2^n")
    return n

def sanitize(r):
    r=np.asarray(r,dtype=np.complex128); r=.5*(r+r.conj().T); r/=np.trace(r)
    log(f"rho shape={r.shape} trace={np.trace(r)} min_eig={np.linalg.eigvalsh(r)[0]:.3e}")
    return r

def cuts(n):
    out=[]
    for k in range(1,n//2+1):
        for A in combinations(range(n),k):
            if n%2==0 and k==n//2 and 0 not in A: continue
            m=sum(1<<q for q in A); out.append((k,m,A))
    expected=2**(n-1)-1
    if len(out)!=expected: raise RuntimeError((len(out),expected))
    return out

def pt(rho,mask,n):
    # Fortran ordering keeps q0 as least-significant bit.
    t=rho.reshape((2,)*(2*n),order="F")
    ax=list(range(2*n))
    for q in range(n):
        if (mask>>q)&1: ax[q],ax[n+q]=ax[n+q],ax[q]
    x=t.transpose(ax).reshape(rho.shape,order="F")
    x=np.array(x,dtype=np.complex128,order="C",copy=True)
    return .5*(x+x.conj().T)

FIELDS=["index","mask","partition_size","qubits_A","qubits_B","min_eigenvalue","status","seconds","rss_gib","peak_rss_gib"]

def completed(path):
    s=set()
    if path.exists():
        try:
            for r in csv.DictReader(path.open()):
                s.add(int(r["mask"]))
        except Exception as e: log(f"warning reading checkpoint: {e}")
    return s

def save(path,row):
    exists=path.exists() and path.stat().st_size>0
    with path.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not exists: w.writeheader()
        w.writerow(row); f.flush()
        try: os.fsync(f.fileno())
        except: pass

def summary(path,n):
    rows=list(csv.DictReader(path.open()))
    print("\nFINAL SUMMARY")
    for k in range(1,n//2+1):
        g=[r for r in rows if int(r["partition_size"])==k]
        vals=[float(r["min_eigenvalue"]) for r in g]
        nn=sum(r["status"]=="NPT_ENTANGLED" for r in g)
        pp=sum(r["status"]=="PPT" for r in g)
        if vals: print(f"{k}|{n-k}: tested={len(g)} NPT={nn} PPT={pp} lambda_min range=[{min(vals):+.6e},{max(vals):+.6e}]")
    if len(rows)==2**(n-1)-1 and all(r["status"]=="NPT_ENTANGLED" for r in rows):
        print("All 511 inequivalent cuts are NPT: rho is entangled across every fixed bipartition.")
        print("For a mixed state, this alone is NOT a PPT-mixture/GME certificate.")

def main():
    global LOG
    LOG=open(LOG_FILE,"a",buffering=1)
    try:
        log(f"START Python={sys.version.split()[0]} NumPy={np.__version__} tol={TOL}")
        p=Path(RHO_FILE)
        log(f"loading {p.resolve()} size={p.stat().st_size/1024**2:.1f}MiB")
        rho=sanitize(np.load(p)); n=nq(rho.shape[0]); C=cuts(n)
        counts={k:sum(x[0]==k for x in C) for k in range(1,n//2+1)}
        log(f"generated {len(C)} cuts counts={counts}")
        out=Path(RESULTS_FILE); done=completed(out) if RESUME else set()
        if done: log(f"RESUME: skipping {len(done)} completed cuts")
        new=0
        for idx,(k,mask,A) in enumerate(C,1):
            if mask in done: continue
            B=tuple(q for q in range(n) if q not in A)
            log(f"CUT {idx}/511 START {k}|{n-k} A={A}")
            t=time.perf_counter()
            rpt=pt(rho,mask,n)
            lm=float(np.linalg.eigvalsh(rpt)[0])
            sec=time.perf_counter()-t
            status="NPT_ENTANGLED" if lm < -TOL else "PPT"
            r=rss()
            save(out,dict(index=idx,mask=mask,partition_size=k,
                 qubits_A=" ".join(map(str,A)),qubits_B=" ".join(map(str,B)),
                 min_eigenvalue=f"{lm:.17e}",status=status,seconds=f"{sec:.6f}",
                 rss_gib="" if r is None else f"{r:.6f}",peak_rss_gib=f"{peak():.6f}"))
            log(f"CUT {idx}/511 DONE lambda_min={lm:+.8e} {status} time={sec:.2f}s")
            del rpt; new+=1
            if new%10==0: gc.collect()
        log(f"SCAN COMPLETE new_results={new}")
        summary(out,n)
    finally:
        log("EXIT"); LOG.close(); LOG=None

if __name__=="__main__":
    main()
