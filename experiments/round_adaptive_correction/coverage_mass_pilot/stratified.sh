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
    if rec["baseline"]["recall_coverage"]<=rec["corrected"]["recall_coverage"]:
        continue
    orig=b.read_pickle(b.OFFICIAL/"shards"/shard/"conformers.pkl")[smi]
    mol=C.Mol(orig[0])
    edges,masks,_=b.ensemble_rotors(mol)
    stratum=(len(edges),len(orig)<=16)
    if i in (955,739,697,781) or not 2<=len(edges)<=4 or count.get(stratum,0)>=2:
        continue
    refs=[C.RemoveHs(r) for r in b.clean_reference(raw,smi)]
    corrected,*_=b.correct(orig,int.from_bytes(hashlib.sha256(f"{b.SEED}:{i}".encode()).digest()[:4],"little"))
    x=distances(refs,[C.RemoveHs(m) for m in orig])
    y=distances(refs,[C.RemoveHs(m) for m in corrected])
    assert np.isclose((x<.75).mean(),rec["baseline"]["recall_coverage"])
    assert np.isclose((y<.75).mean(),rec["corrected"]["recall_coverage"])
    lost=np.flatnonzero((x<.75)&(y>=.75))
    retained=np.flatnonzero((x<.75)&(y<.75))
    targets=np.r_[lost[:3],retained[:1]]
    props=A.MMFFGetMoleculeProperties(mol,mmffVariant="MMFF94s")
    field=A.MMFFGetMoleculeForceField(mol,props,nonBondedThresh=100.)
    heavy=C.RemoveHs(mol)
    conf=heavy.GetConformer()
    atoms=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
    estimates=[]
    for seed in range(4):
        mol=C.Mol(orig[seed%2])
        field=A.MMFFGetMoleculeForceField(mol,props,nonBondedThresh=100.)
        angles=(qmc.Sobol(len(edges),scramble=True,seed=seed).random_base2(11)*2-1)*np.pi
        coords=b.rotate(np.repeat(mol.GetConformer().GetPositions()[None],len(angles),axis=0),angles,edges,masks)
        energy=np.array([field.CalcEnergy(c.ravel().tolist()) for c in coords])
        weight=np.exp(-(energy-energy.min())/b.KT)
        weight/=weight.sum()
        mass=np.zeros(len(targets))
        hits=np.zeros(len(targets),dtype=int)
        for xyz,w in zip(coords,weight):
            for j,k in enumerate(atoms):
                conf.SetAtomPosition(j,xyz[k])
            inside=np.array([A.GetBestAlignmentTransform(refs[j],heavy,maxIters=50)[0]<.75 for j in targets])
            mass+=w*inside
            hits+=inside
        estimates.append({"ess":round(float(1/(weight@weight)),1),"np":np.round(len(orig)*mass,5).tolist(),"hits":hits.tolist()})
    print(json.dumps({"row":i,"rotors":len(edges),"N":len(orig),"lost_total":len(lost),"lost_tested":min(len(lost),3),"targets":targets.tolist(),"geometry_order":[0,1,0,1],"replicates":estimates}),flush=True)
    count[stratum]=count.get(stratum,0)+1
    if sum(count.values())==12:
        break
PY