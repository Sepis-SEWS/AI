"""Frozen v2-16 research evaluation, no retraining or Test-based selection.
Run once after accepting the previously reused v1 Test cohort limitation.
"""
from __future__ import annotations
import hashlib
import json
import gc
import argparse
import numpy as np
import joblib
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             roc_curve, confusion_matrix, precision_recall_curve)
from run_adaptive_search import ROOT, MANIFEST, BASELINE, read_raw, endpoints, atomic_json
from run_history_feature_search import construct
from evaluate_utility import utility_components

OUT=ROOT/"reports/final_v2"
CAND=ROOT/"reports/tree_v2_16/final/d8767483601d3c60"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def logits(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)
def predict(bundle,raw,off,explain=False):
    # Per-patient batches limit memory; original feature construction unchanged.
    model=bundle["model"]
    model.set_params(device="cpu")
    preds=[]; importance=None; n=0
    for i in range(0,len(off)-1,256):
        o=off[i:min(i+256,len(off)-1)+1]
        if not np.any(np.diff(o)>=24): continue
        x=construct(raw[o[0]:o[-1]],o-o[0],np.asarray(bundle["median"]),np.asarray(bundle["scale"]),"personal")
        p=model.predict_proba(x)[:,1]
        preds.append(p)
        if explain and n<2048:
            z=x[:min(len(x),2048-n)]
            c=model.get_booster().predict(xgb.DMatrix(z),pred_contribs=True)[:,:-1]
            s=np.abs(c).sum(0); importance=s if importance is None else importance+s; n+=len(z)
    p=np.concatenate(preds)
    if not np.isfinite(p).all(): raise ValueError("Nonfinite predictions")
    return p,importance/n if n else None
def evaluation(y,off,p,threshold,cal):
    rr,_=endpoints(off); yy=y[rr]; q=cal.predict_proba(logits(p))[:,1]
    if len(p)!=len(rr): raise ValueError("Score alignment")
    a=p>=threshold
    tn,fp,fn,tp=confusion_matrix(yy,a,labels=[0,1]).ravel()
    alarms=np.zeros(len(y),dtype=bool); alarms[rr]=a
    actual=best=inactive=0.; pos=det=neg=false=0
    for l,r in zip(off[:-1],off[1:]):
        label=y[l:r]; z=alarms[l:r]
        u,v,ideal=utility_components(label)
        actual+=float(np.where(z,u,v).sum())
        best+=float(np.where(ideal,u,v).sum()); inactive+=float(v.sum())
        if label.any(): pos+=1; det+=int(z.any())
        else: neg+=1; false+=int(z.any())
    bins=np.minimum((q*10).astype(int),9)
    ece=sum(float((bins==i).mean())*abs(float(q[bins==i].mean()-yy[bins==i].mean())) for i in range(10) if (bins==i).any())
    return dict(patients=len(off)-1,scored_patients=int(np.sum(np.diff(off)>=24)),rows=len(rr),positive_rate=float(yy.mean()),
        ap=float(average_precision_score(yy,p)),auroc=float(roc_auc_score(yy,p)),
        brier_raw=float(brier_score_loss(yy,p)),brier_calibrated=float(brier_score_loss(yy,q)),ece_calibrated=ece,
        threshold_raw=float(threshold),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),
        precision=float(tp/max(tp+fp,1)),confusion=dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)),
        normalized_utility=(actual-inactive)/(best-inactive),
        positive_patient_any_alert=det/pos,negative_patient_any_alert=false/neg)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test",action="store_true",help="Evaluate fixed policy on previously used v1 Test cohort; no tuning")
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    result=OUT/"test.json"
    if a.test and result.exists():
        print(result.read_text()); print("Existing final result; no repeat evaluation"); return
    groups=json.loads(MANIFEST.read_text(encoding="utf-8"))["split"]
    if tuple(len(groups[k]) for k in ("train","validation","test"))!=(25814,6454,8068) or len(set(groups["train"]+groups["validation"]+groups["test"]))!=40336: raise ValueError("Split mismatch")
    bundle=joblib.load(CAND/"model.joblib")
    expected=json.loads((CAND/"done.json").read_text())["config"]
    if bundle["config"]!=expected or expected["mode"]!="personal": raise ValueError("Wrong frozen model")
    hashes=dict(model=sha(CAND/"model.joblib"),manifest=sha(MANIFEST))
    policy=OUT/"policy.json"
    if a.test:
        frozen=json.loads(policy.read_text())
        if frozen["hashes"]!=hashes: raise ValueError("Frozen inputs changed")
        if sha(OUT/"calibrator.joblib")!=frozen["calibrator_sha256"]: raise ValueError("Calibrator changed")
        cal=joblib.load(OUT/"calibrator.joblib")
        raw,y,off=read_raw(groups["test"])
        pred,_=predict(bundle,raw,off)
        report=evaluation(y,off,pred,frozen["threshold_raw"],cal)
        report.update(scope="previously used v1 Test cohort; fixed v2 candidate; not fresh external validation",hashes=hashes)
        atomic_json(result,report); print(json.dumps(report,indent=2)); return
    if policy.exists():
        print(policy.read_text()); print("Existing frozen policy; use --test"); return
    raw,y,off=read_raw(groups["validation"]); rr,_=endpoints(off)
    with np.load(BASELINE,allow_pickle=False) as b:
        ids=np.repeat(groups["validation"],np.maximum(np.diff(off)-23,0))
        if not np.array_equal(ids,b["patient_ids"].astype(str)) or not np.array_equal(y[rr],b["labels"]) or not np.array_equal(raw[rr,-1],b["icul_os"]): raise ValueError("Validation alignment")
    pred,imp=predict(bundle,raw,off,True); old=np.load(CAND/"scores.npy",allow_pickle=False)
    if pred.shape!=old.shape or not np.allclose(pred,old,atol=2e-5,rtol=1e-4): raise ValueError("Saved score reproduction mismatch")
    # Calibration and threshold chosen on Validation ONLY; reported Validation metrics are apparent fit.
    cal=LogisticRegression(C=1,max_iter=1000).fit(logits(pred),y[rr])
    fpr,tpr,cut=roc_curve(y[rr],pred)
    feasible=np.flatnonzero((fpr<=.05)&np.isfinite(cut))
    if not len(feasible): raise ValueError("No finite feasible threshold")
    threshold=float(cut[feasible[np.argmax(tpr[feasible])]])
    report=evaluation(y,off,pred,threshold,cal)
    report.update(scope="reused Validation; apparent calibration/threshold fit",max_score_diff=float(np.max(np.abs(pred-old))),shap_top_indices=[dict(index=int(i),mean_abs=float(imp[i])) for i in np.argsort(-imp)[:20]])
    joblib.dump(cal,OUT/"calibrator.joblib")
    atomic_json(OUT/"validation.json",report)
    atomic_json(policy,dict(hashes=hashes,threshold_raw=threshold,calibrator_sha256=sha(OUT/"calibrator.joblib"),rule="maximize Validation sensitivity subject to specificity >=0.95",first_23="no alerts",test="prior v1 Test cohort; never use for tuning"))
    print(json.dumps(report,indent=2)); print("POLICY LOCKED; Test not read")
if __name__=="__main__": main()
