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
count=0
for shard,i,raw,smi in jobs:
    rec=keys[i]
    if i not in (697,770,986):
        continue
    if rec["baseline"]["recall_coverage"]<=rec["corrected"]["recall_coverage"]:
        continue
    orig=b.read_pickle(b.OFFICIAL/"shards"/shard/"conformers.pkl")[smi]
    mol=C.Mol(orig[0])
    edges,masks,_=b.ensemble_rotors(mol)
    if not 2<=len(edges)<=4:
        continue
    refs=[C.RemoveHs(r) for r in b.clean_reference(raw,smi)]
    corrected,*_=b.correct(orig,int.from_bytes(hashlib.sha256(f"{b.SEED}:{i}".encode()).digest()[:4],"little"))
    x=distances(refs,[C.RemoveHs(m) for m in orig])
    y=distances(refs,[C.RemoveHs(m) for m in corrected])
    assert np.isclose((x<.75).mean(),rec["baseline"]["recall_coverage"])
    assert np.isclose((y<.75).mean(),rec["corrected"]["recall_coverage"])
    lost=np.flatnonzero((x<.75)&(y>=.75))
    props=A.MMFFGetMoleculeProperties(mol,mmffVariant="MMFF94s")
    field=A.MMFFGetMoleculeForceField(mol,props,nonBondedThresh=100.)
    heavy=C.RemoveHs(mol)
    conf=heavy.GetConformer()
    atoms=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
    lost=np.array([{697:5,770:0,986:8}[i]])
    samples=[]
    for seed in range(20261126,20261190):
        result,*_=b.correct(orig,seed)
        models=[C.RemoveHs(m) for m in result]
        samples.append([sum(A.GetBestAlignmentTransform(refs[j],m,maxIters=50)[0]<.75 for m in models) for j in lost])
    print(json.dumps({"row":i,"observed_mean":np.mean(samples,axis=0).tolist(),"observed_hit":np.mean(np.array(samples)>0,axis=0).tolist()}),flush=True)
    estimates=[]
    for seed in range(2*len(orig)):
        mol=C.Mol(orig[seed%len(orig)])
        field=A.MMFFGetMoleculeForceField(mol,props,nonBondedThresh=100.)
        angles=(qmc.Sobol(len(edges),scramble=True,seed=seed).random_base2(11)*2-1)*np.pi
        coords=b.rotate(np.repeat(mol.GetConformer().GetPositions()[None],len(angles),axis=0),angles,edges,masks)
        energy=np.array([field.CalcEnergy(c.ravel().tolist()) for c in coords])
        weight=np.exp(-(energy-energy.min())/b.KT)
        weight/=weight.sum()
        mass=np.zeros(len(lost))
        hits=np.zeros(len(lost),dtype=int)
        for xyz,w in zip(coords,weight):
            for j,k in enumerate(atoms):
                conf.SetAtomPosition(j,xyz[k])
            inside=np.array([A.GetBestAlignmentTransform(refs[j],heavy,maxIters=50)[0]<.75 for j in lost])
            mass+=w*inside
            hits+=inside
        estimates.append({"ess":round(float(1/(weight@weight)),1),"np":np.round(len(orig)*mass,5).tolist(),"hits":hits.tolist()})
    print(json.dumps({"row":i,"rotors":len(edges),"N":len(orig),"lost_indices":lost.tolist(),"geometry_order":[k%len(orig) for k in range(2*len(orig))],"replicates":estimates}),flush=True)
    for repeat in range(2):
        block=estimates[repeat*len(orig):(repeat+1)*len(orig)]
        p=np.asarray([e["np"] for e in block])/len(orig)
        print(json.dumps({"row":i,"repeat":repeat,"expected_count":p.sum(axis=0).tolist(),"independent_hit":(1-np.prod(1-p,axis=0)).tolist(),"minimum_ess":min(e["ess"] for e in block),"zero_hit_geometries":np.sum(np.asarray([e["hits"] for e in block])==0,axis=0).tolist()}),flush=True)
    count+=1
    if count==3:
        break
PY