cd /home/jovyan/bishe/conformer-research/torsional-diffusion && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/venv/bin/python -u - <<'PY'
import importlib.util, json, hashlib, random
import numpy as np
from scipy.stats import qmc
path="../experiments/round_adaptive_correction/paper_table1/run.py"
spec=importlib.util.spec_from_file_location("benchmark",path)
b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.REFERENCE=b.read_pickle(b.TRUTH)
saved=json.load(open("../experiments/round_adaptive_correction/paper_table1/rows_1000_matched/results.json"))["rows"]
keys={r["csv_row"]:r for r in saved if r.get("status")=="ensemble_difference"}
delta=np.asarray([r["corrected"]["recall_coverage"]-r["baseline"]["recall_coverage"] for r in keys.values()])
print("ROWS",len(delta),"NET_DOWN",sum(delta<0),"UP",sum(delta>0),"TIED",sum(delta==0),flush=True)
jobs=[(shard,i,raw,smi) for shard,items in b.load_jobs(1000).items() for i,raw,smi in items if i in keys]
random.Random(20261126).shuffle(jobs)
C,A=b.Chem,b.AllChem
def distances(refs, samples):
    return np.array([[A.GetBestAlignmentTransform(r,s,maxIters=50)[0] for s in samples] for r in refs]).min(axis=1)
count={}
for shard,i,raw,smi in jobs:
    rec=keys[i]
    orig=b.read_pickle(b.OFFICIAL/"shards"/shard/"conformers.pkl")[smi]
    mol=C.Mol(orig[0])
    edges,masks,_=b.ensemble_rotors(mol)
    if not 2<=len(edges)<=4:
        continue
    change=rec["corrected"]["recall_coverage"]-rec["baseline"]["recall_coverage"]
    group=int(np.sign(change))
    stratum=(group,len(edges),len(orig)<=16)
    quota=2 if (len(edges)<=3)==(len(orig)<=16) else 1
    if count.get(stratum,0)>=quota or sum(v for k,v in count.items() if k[0]==group)>=10:
        continue
    refs=[C.RemoveHs(r) for r in b.clean_reference(raw,smi)]
    corrected,*_=b.correct(orig,int.from_bytes(hashlib.sha256(f"{b.SEED}:{i}".encode()).digest()[:4],"little"))
    x=distances(refs,[C.RemoveHs(m) for m in orig])
    y=distances(refs,[C.RemoveHs(m) for m in corrected])
    assert np.isclose((x<.75).mean(),rec["baseline"]["recall_coverage"])
    assert np.isclose((y<.75).mean(),rec["corrected"]["recall_coverage"])
    lost=np.flatnonzero((x<.75)&(y>=.75))
    targets=np.arange(len(refs))
    samples=[]
    for seed in range(20261126,20261158):
        result,*_=b.correct(orig,seed)
        models=[C.RemoveHs(m) for m in result]
        samples.append([sum(A.GetBestAlignmentTransform(r,m,maxIters=50)[0]<.75 for m in models) for r in refs])
    print(json.dumps({"row":i,"group":group,"rotors":len(edges),"N":len(orig),"before":(x<.75).tolist(),"after":(y<.75).tolist(),"mean":np.mean(samples,axis=0).tolist(),"hit":np.mean(np.array(samples)>0,axis=0).tolist()}),flush=True)
    count[stratum]=count.get(stratum,0)+1
    if sum(count.values())==30:
        break
PY
