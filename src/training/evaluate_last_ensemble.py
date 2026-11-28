"""Last exploratory validation-only ensemble search. No training, no Test reads.
Retrieve a small explicit set of archived validation scores using git show.
"""
from pathlib import Path
import io
import json
import subprocess
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"reports"
ARCHIVE="origin/archive/v2-experiments-20261128"
OUT=REPORT/"final_v2"/"exploratory_ensemble.json"
SOURCES={
    "personal":"tree_v2_16/final/d8767483601d3c60/scores.npy",
    "segments":"tree_v2_15/final/26e05b4475b93704/scores.npy",
    "lgb":"adaptive_v2_11/9d104a11b72f968b/scores.npy",
    "xgb":"adaptive_v2_11/2303fd2bb96b3acc/scores.npy",
    "xgb_over":"adaptive_v2_11/a4a15cba9474ee45/scores.npy",
    "cat":"adaptive_v2_11/23c0f780ce05ce76/scores.npy",
    "gru":"adaptive_v2_11/b0a6e665e1f35184/scores.npy",
}
EXPECTED={"personal":.20512038364974094,"segments":.20265915530339149,
          "lgb":.19472227794998986,"xgb":.19005079946597653,
          "xgb_over":.18700523718133683,"cat":.17280202931822736,"gru":.17106707818264177}
def load(path):
    # git output is binary, not text; no working-tree restore or overwrite.
    raw=subprocess.check_output(["git","show",f"{ARCHIVE}:reports/{path}"],cwd=ROOT)
    return np.load(io.BytesIO(raw),allow_pickle=False).astype(float)
def ap(y,p):
    return float(average_precision_score(y,p))
def main():
    with np.load(REPORT/"v2_ensemble_validation_scores.npz",allow_pickle=False) as a:
        ids=a["patient_ids"].astype(str); y=a["labels"].astype(int)
        p={k:load(v) for k,v in SOURCES.items()}
        p["lstm"]=a["lstm_v2_scores"].astype(float)
    if len(y)!=108748 or len(np.unique(ids))!=4960: raise ValueError("Unexpected Validation cohort")
    for k,v in p.items():
        if v.shape!=y.shape or not np.isfinite(v).all() or np.any((v<0)|(v>1)):
            raise ValueError(f"Invalid score array {k}")
        if k in EXPECTED and abs(ap(y,v)-EXPECTED[k])>1e-7:
            raise ValueError(f"Archived score/label alignment check failed: {k}")
    unique,inverse=np.unique(ids,return_inverse=True)
    positive=np.zeros(len(unique),int); np.maximum.at(positive,inverse,y)
    strata=np.array([s.split("/")[0]+":"+str(z) for s,z in zip(unique,positive)])
    fit,hold=train_test_split(np.arange(len(unique)),test_size=.5,random_state=42,stratify=strata)
    a=np.isin(inverse,fit); b=np.isin(inverse,hold)
    names=list(p); raw=np.column_stack([p[k] for k in names])
    # ECDF fitted on tuning patients only. Apply the same mapping to comparison patients.
    rank=np.column_stack([np.searchsorted(np.sort(raw[a,i]),raw[:,i],side="right")/int(a.sum()) for i in range(len(names))])
    best=None; count=0; leaders={}
    def evaluate(w,kind,family):
        nonlocal best,count
        matrix=raw if kind=="raw" else rank
        score=ap(y[a],matrix[a]@w); count+=1
        r=dict(mode=kind,family=family,weights={k:float(v) for k,v in zip(names,w) if v>1e-9},tuning_ap=score)
        if family not in leaders or score>leaders[family]["tuning_ap"]: leaders[family]=r
        if best is None or score>best["tuning_ap"]: best=r
    eye=np.eye(len(names))
    for kind in ("raw","rank"):
        for i in range(1,len(names)):
            for w in (.1,.25,.5,.75,.9):
                evaluate(w*eye[0]+(1-w)*eye[i],kind,kind+"_pair")
        # Prespecified equal-weight multi-model groups.
        for k in (3,4,5,8):
            evaluate(eye[:k].mean(0),kind,kind+"_multi")
        # Greedy weight addition; only tuning patients determine additions.
        m=raw if kind=="raw" else rank
        w=eye[0].copy()
        for step in range(8):
            candidates=[]
            for i in range(len(names)):
                trial=.85*w+.15*eye[i]
                candidates.append((ap(y[a],m[a]@trial),trial))
            w=max(candidates,key=lambda x:x[0])[1]
            evaluate(w,kind,kind+"_greedy")
    w=np.array([best["weights"].get(k,0.) for k in names])
    matrix=raw if best["mode"]=="raw" else rank
    score=matrix@w
    def metrics(s,mask):
        return dict(ap=ap(y[mask],s[mask]),auroc=float(roc_auc_score(y[mask],s[mask])))
    # Paired patient bootstrap for the one frozen candidate on comparison patients.
    rng=np.random.default_rng(42)
    rows=[np.flatnonzero(inverse==i) for i in hold]
    deltas=[]
    for _ in range(200):
        idx=np.concatenate([rows[j] for j in rng.integers(0,len(rows),len(rows))])
        if len(np.unique(y[idx]))==2: deltas.append(ap(y[idx],score[idx])-ap(y[idx],p["personal"][idx]))
    ci=np.percentile(deltas,[2.5,97.5]).tolist()
    delta=ap(y[b],score[b])-ap(y[b],p["personal"][b])
    report=dict(scope="exploratory reused Validation only; base models previously selected using full Validation; no independent test",
        test_patients_evaluated=0,training_performed=False,tuning_patients=len(fit),comparison_patients=len(hold),
        candidates=count,baseline_full=metrics(p["personal"],np.ones(len(y),bool)),
        baseline_comparison=metrics(p["personal"],b),selected=best,
        ensemble_comparison=metrics(score,b),ensemble_full_exploratory=metrics(score,np.ones(len(y),bool)),
        comparison_ap_delta=delta,comparison_patient_bootstrap_ci=ci,
        improvement_supported=bool(delta>=.005 and ci[0]>0),
        family_tuning_leaders=leaders,
        decision="Keep frozen v2-16 and its Test result; ensemble is exploratory only, even if improved.")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); print("NO TEST READ; frozen model unchanged")
if __name__=="__main__": main()
