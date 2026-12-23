"""Matched nested outer-user kernel comparisons with resumable inner fits."""
import argparse
import hashlib
import json
import sys
import time
from datetime import timedelta
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from action_delay_kernels import ROOT,KernelModel,lm
from behavioural_analysis import interval as bootstrap


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--family",choices=["weibull","gamma"],required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    out=Path(__file__).parent/"results/kernel_comparisons"/(args.family+("_smoke" if args.smoke else ""));out.mkdir(parents=True,exist_ok=True)
    sys.stdout=(out/"run.stdout.log").open("a",encoding="utf8",buffering=1);sys.stderr=(out/"run.stderr.log").open("a",encoding="utf8",buffering=1)
    torch.set_num_threads(2)
    config_path=ROOT/"study/experiments/configs/lampp_v1_primary_frozen.json";config=json.loads(config_path.read_text())
    checks=json.loads((Path(__file__).parent/"action_kernel_checks.json").read_text());assert checks["status"]=="passed"
    if args.smoke:config.update(max_epochs=12,patience=6,l2_grid=[.0001],inner_cv_folds=2)
    paths=[Path(__file__),Path(__file__).with_name("action_delay_kernels.py"),ROOT/"study/analysis/nested_cv.py",config_path]
    identity={"family":args.family,"device":args.device,"smoke":args.smoke,"source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in paths},"config":config}
    identity_path=out/"identity.json"
    if identity_path.exists():assert json.loads(identity_path.read_text())==identity,"Run inputs changed; use a separate result directory"
    else:identity_path.write_text(json.dumps(identity,indent=2))
    KernelModel.family=args.family;lm.LamppModel=KernelModel
    source=ROOT/"LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv";manifest=ROOT/"study/experiments/results/v4_p0/user_split_manifest.csv"
    timelines=lm.source.read_timelines(source,lm.source.read_manifest(manifest),timedelta(minutes=15),include_confirmatory=False)
    intervals,components,counts=lm.build_sequences(timelines,config["warmup_completed_stays"])
    matrix=lm.hashed_action_matrix(components,config["action_hash_features"]);users=np.asarray(sorted({i.user_id for i in intervals}))
    assert len(users)==781 and len(intervals)==24268
    device=torch.device(args.device);folds=[];per_user={}
    outer=GroupKFold(n_splits=5,shuffle=True,random_state=config["seed"])
    for fold,(tr,te) in enumerate(outer.split(users,groups=users)):
        if args.smoke and fold>0:break
        final_path=out/f"fold_{fold}.json"
        if final_path.exists() and (out/f"fold_{fold}.pt").exists():
            record=json.loads(final_path.read_text());folds.append(record);per_user.update(record["per_user_nll"]);continue
        seed=config["seed"]+1000*fold+100
        train_users=users[tr];test_users=set(users[te]);records={}
        inner=list(GroupKFold(n_splits=config["inner_cv_folds"],shuffle=True,random_state=seed).split(train_users,groups=train_users))
        for l2 in config["l2_grid"]:
            scores=[];epochs=[]
            for j,(itr,iva) in enumerate(inner):
                path=out/f"fold_{fold}_l2_{l2}_inner_{j}.json"
                if path.exists():item=json.loads(path.read_text())
                else:
                    a,b=set(train_users[itr]),set(train_users[iva]);assert a.isdisjoint(b) and not (a|b)&test_users
                    train=lm.build_batch(intervals,a,a,counts,matrix,components,device)
                    valid=lm.build_batch(intervals,b,a,counts,matrix,components,device)
                    start=time.perf_counter()
                    model,epoch,score=lm.train_with_validation(train,valid,"learned",float(l2),config,seed+j)
                    shape=float((torch.nn.functional.softplus(model.action_sigma_raw)+.05).detach())
                    item={"fold":fold,"l2":l2,"inner_fold":j,"best_epoch":epoch,"validation_user_nll":score,"shape":shape,"seconds":time.perf_counter()-start}
                    assert np.isfinite(score) and np.isfinite(shape)
                    path.write_text(json.dumps(item,indent=2));del train,valid,model
                scores.append(item["validation_user_nll"]);epochs.append(item["best_epoch"])
                print(json.dumps(item),flush=True)
            records[str(l2)]={"fold_scores":scores,"fold_epochs":epochs,"mean_score":float(np.mean(scores))}
        selected=min(records,key=lambda k:records[k]["mean_score"]);epochs=max(1,int(round(median(records[selected]["fold_epochs"]))))
        train=lm.build_batch(intervals,set(train_users),set(train_users),counts,matrix,components,device)
        test=lm.build_batch(intervals,test_users,set(train_users),counts,matrix,components,device)
        model=lm.fit_for_epochs(train,"learned",float(selected),epochs,config,config["seed"]+fold)
        score,values,_=lm.user_mean_nll(model,test)
        assert np.isfinite(score) and all(np.isfinite(list(values.values())))
        with torch.no_grad():
            alpha,location,shape=model.action_parameters(test.action_features)
            nll=model.interval_nll(test)[0].cpu().numpy()
        selected_intervals=[it for it in intervals if it.user_id in test_users]
        pd.DataFrame({"user_id":[it.user_id for it in selected_intervals],"interval_end":[it.end.isoformat() for it in selected_intervals],"nll":nll}).to_csv(out/f"fold_{fold}_intervals.csv",index=False)
        record={"fold":fold,"train_users":len(tr),"test_users":len(te),"selected_l2":float(selected),"selected_epochs":epochs,"inner":records,
            "test_mean_user_interval_nll":score,"per_user_nll":values,"shape":float(shape),"log_scale_range":[float(location.min()),float(location.max())],"action_magnitude_range":[float(alpha.min()),float(alpha.max())],
            "parameter_count":sum(p.numel() for p in model.parameters())}
        torch.save(model.state_dict(),out/f"fold_{fold}.pt");final_path.write_text(json.dumps(record,indent=2));folds.append(record);per_user.update(values)
        print(json.dumps({"completed_fold":fold,"score":score,"shape":float(shape)}),flush=True)
        del train,test,model
    reference=pd.read_csv(ROOT/"study/experiments/results/ar_mpp_exploratory_figures_20260802/source_data/interval_diagnostics.csv").groupby("user_id").ar_mpp_nll.mean()
    evaluated=pd.Series(per_user).sort_index();gain,lo,hi=bootstrap(reference.loc[evaluated.index]-evaluated,config["seed"]+910)
    result={"status":"complete","engineering_smoke":args.smoke,"family":args.family,"folds":folds,"mean_user_nll":float(evaluated.mean()),"users":len(evaluated),
        "gain_over_log_normal":gain,"gain_ci95":[lo,hi],"confirmatory_payloads_parsed":0,"input_sha256":digest(source),"manifest_sha256":digest(manifest)}
    if not args.smoke:assert len(folds)==5 and len(evaluated)==781
    (out/"results.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="folds"}),flush=True)


if __name__=="__main__":main()
