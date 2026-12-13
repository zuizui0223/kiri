"""Export V0.21 fitted parameters and verify against actual 2022 predictions.
No refit, no new model selection; cover-only retained for available predictor support.
"""
import argparse,json,pathlib,hashlib
import numpy as np
import pandas as pd
import joblib
from kiri.cover_score import scalar_pipeline,predict_cover

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    m=root/"frozen_candidate_models.joblib";p=root/"external_predictions.csv.gz"
    models=joblib.load(m)["models"];d=pd.read_csv(p)
    report=dict(status="frozen_cover_only_score_export_not_deployment",source_run=48969465393,
      model_sha256=hashlib.sha256(m.read_bytes()).hexdigest(),cases={})
    for case in ("primary","strict"):
        x=models[case]["cover_only"]
        if x["kind"]!="logistic" or x["features"]!=["logit_cover"]:raise ValueError("wrong frozen model")
        params=dict(first=scalar_pipeline(x["model"]),calibration=scalar_pipeline(x["calibrator"]))
        q=d[d.reference_case==case].copy()
        if q.empty or not q.slot.str.startswith("2022-").all():raise ValueError("missing external evaluation rows")
        pred=predict_cover(q.cloud_fraction,params)
        if not np.allclose(pred,q.p_cover_only,rtol=1e-9,atol=1e-11):raise ValueError("frozen prediction replay mismatch")
        report["cases"][case]=dict(parameters=params,replayed_rows=len(q),
          max_abs_replay_error=float(np.max(abs(pred-q.p_cover_only))),
          score_at_zero_cover=float(predict_cover(0.,params)),
          score_at_full_cover=float(predict_cover(1.,params)))
    report["scope"]="Cloudnet support-conditioned gate fraction, fitted 2023, evaluated 2022; Europe/Arctic stations; requested 150–1450m AGL, not surface fog."
    (out/"frozen_cover_parameters.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
