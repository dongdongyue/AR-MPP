"""R1C2: validation-selected post-fit attenuation, with untouched outer weights."""
import argparse
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.special import ndtr, log_ndtr
from sklearn.model_selection import GroupKFold
from action_delay_kernels import ROOT, lm
import likelihood_diagnostics as diag

HERE = Path(__file__).parent
OUT = HERE / 'results/time_decay_sensitivity'
HALVES = [6., 24., 72., 168., math.inf]
HORIZONS = [6, 24, 72, 168]


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')


def integral(a, b, mu, sigma, half, nodes=96):
    """Integrate attenuated density in normal coordinates; never renormalize."""
    a, b, mu = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(mu, float))
    assert np.all(a >= 0) and np.all(b >= a) and sigma > 0 and half > 0
    za = np.where(a > 0, (np.log(np.maximum(a, 1e-300))-mu)/sigma, -np.inf)
    zb = (np.log(np.maximum(b, 1e-300))-mu)/sigma
    if math.isinf(half):
        return np.where(za > 0, ndtr(-za)-ndtr(-zb), ndtr(zb)-ndtr(za))
    lo, hi = np.clip(za, -12, 12), np.clip(zb, -12, 12)
    x, w = np.polynomial.legendre.leggauss(nodes)
    result = np.empty(a.size)
    # ponytail: bounded chunks keep quadrature memory independent of action count.
    for start in range(0, a.size, 4096):
        sl = slice(start, start+4096)
        mid = (lo.flat[sl]+hi.flat[sl])/2
        width = (hi.flat[sl]-lo.flat[sl])/2
        z = mid[:, None]+width[:, None]*x
        age = np.exp(np.clip(mu.ravel()[sl,None] + sigma*z, -745, 700))
        result[sl] = width * (np.exp(-z*z/2-math.log(2)*age/half) @ w)/math.sqrt(2*math.pi)
    return result.reshape(a.shape)


def self_check():
    errors=[]
    for mu in [-3., 2., 7.]:
        for sigma in [.2, .85, 2.]:
            for a,b in [(0.,6.),(2.,170.),(100.,268.)]:
                for half in HALVES:
                    value=float(integral(a,b,mu,sigma,half))
                    za=-12 if a==0 else max(-12,(math.log(a)-mu)/sigma)
                    zb=min(12,(math.log(b)-mu)/sigma)
                    ref=quad(lambda z: math.exp(-z*z/2-(0 if math.isinf(half) else math.log(2)*math.exp(mu+sigma*z)/half))/math.sqrt(2*math.pi),za,zb,epsabs=1e-12)[0] if zb>za else 0
                    errors.append(abs(value-ref))
                    assert -1e-12 <= value <= float(integral(a,b,mu,sigma,math.inf))+1e-12
    assert max(errors)<1e-9, max(errors)
    return {'max_quad_error':max(errors),'status':'passed'}


def evaluate(selected, components, batch, model, routine=None):
    p=diag.parameter_arrays(model,batch)
    rp=diag.parameter_arrays(routine,batch) if routine is not None else None
    rows=[]; edges=[]
    for i,it in enumerate(selected):
        landmarks=[it.start]+sorted({components[j].time for j in it.active_action_ids if it.start<components[j].time<it.end})
        for landmark in landmarks:
            elapsed=(landmark-it.start).total_seconds()/3600
            remaining=(it.end-landmark).total_seconds()/3600
            ids=[j for j in it.active_action_ids if components[j].time<=landmark]
            idx=len(rows)
            rows.append((it.user_id,i,elapsed,remaining,it.has_event))
            edges.extend((idx,j,(landmark-components[j].time).total_seconds()/3600) for j in ids)
    frame=pd.DataFrame(rows,columns=['user_id','interval','elapsed','remaining','event'])
    ix=frame.interval.to_numpy(); elapsed=frame.elapsed.to_numpy()
    edge=np.asarray(edges,float).reshape(-1,3); dest=edge[:,0].astype(int); ids=edge[:,1].astype(int); ages=edge[:,2]
    outputs=[]; max_error=0.
    for horizon in HORIZONS:
        known=frame.event.to_numpy() | (frame.remaining.to_numpy()>=horizon)
        y=(frame.event.to_numpy() & (frame.remaining.to_numpy()<=horizon)).astype(float)
        def hazard(par):
            mu=par['routine_mu'][ix]; s=par['routine_sigma']
            lower=np.where(elapsed>0,(np.log(np.maximum(elapsed,1e-300))-mu)/s,-np.inf)
            upper=(np.log(elapsed+horizon)-mu)/s
            return -log_ndtr(-upper)+log_ndtr(-lower)
        base=hazard(p)
        predictions={}
        for half in HALVES:
            v=integral(ages,ages+horizon,p['action_mu'][ids],p['action_sigma'],half)
            if not math.isinf(half):
                fine=integral(ages,ages+horizon,p['action_mu'][ids],p['action_sigma'],half,192)
                error=np.bincount(dest,weights=p['action_alpha'][ids]*abs(v-fine),minlength=len(frame)).max(initial=0)
                max_error=max(max_error,float(error))
                assert error<1e-7, error
                v=fine
            extra=np.bincount(dest,weights=p['action_alpha'][ids]*v,minlength=len(frame))
            predictions[str(int(half)) if math.isfinite(half) else 'original']=-np.expm1(-base-extra)
        if rp is not None: predictions['routine']=-np.expm1(-hazard(rp))
        for mode,prob in predictions.items():
            assert np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
            part=pd.DataFrame({'user_id':frame.user_id[known], 'brier':(prob[known]-y[known])**2,'predicted':prob[known],'observed':y[known]})
            means=part.groupby('user_id').mean();means['landmarks']=part.groupby('user_id').size()
            means['horizon']=horizon;means['mode']=mode
            outputs.append(means.reset_index())
    return pd.concat(outputs,ignore_index=True),max_error


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    checks=self_check();print(checks,flush=True)
    if args.check:return
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    config_path=ROOT/'study/experiments/configs/lampp_v1_primary_frozen.json'
    primary_path=ROOT/'study/experiments/results/lampp_v1_nested_converged/nested_results.json'
    source=ROOT/'LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv'
    manifest=ROOT/'study/experiments/results/v4_p0/user_split_manifest.csv'
    paths=[Path(__file__),Path(lm.__file__),config_path,primary_path,source,manifest]
    identity={'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'halves_hours':[6,24,72,168,'infinity'],'selection':'equal-horizon average of pooled inner held-out user-mean Brier; ties prefer less attenuation','post_fit':True}
    identity_path=OUT/'identity.json'
    if identity_path.exists():assert json.loads(identity_path.read_text())==identity
    else:write(identity_path,identity)
    config=json.loads(config_path.read_text());primary=json.loads(primary_path.read_text())
    timelines=lm.source.read_timelines(source,lm.source.read_manifest(manifest),timedelta(minutes=15),include_confirmatory=False)
    intervals,components,counts=lm.build_sequences(timelines,config['warmup_completed_stays'])
    matrix=lm.hashed_action_matrix(components,config['action_hash_features']);users=np.asarray(sorted({it.user_id for it in intervals}))
    assert len(users)==781 and len(intervals)==24268
    device=torch.device('cpu');all_outer=[];selection=[]
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=config['seed']).split(users,groups=users)):
        train_users=users[tr];test_users=set(users[te]);settings=primary['folds'][fold]['learned'];seed=config['seed']+1000*fold+100
        inner_rows=[]
        for j,(itr,iva) in enumerate(GroupKFold(n_splits=4,shuffle=True,random_state=seed).split(train_users,groups=train_users)):
            a,b=set(train_users[itr]),set(train_users[iva]);assert a.isdisjoint(b) and not (a|b)&test_users
            path=OUT/f'fold_{fold}_inner_{j}.csv';meta=OUT/f'fold_{fold}_inner_{j}.json'
            if path.exists() and meta.exists():part=pd.read_csv(path)
            else:
                train=lm.build_batch(intervals,a,a,counts,matrix,components,device);valid=lm.build_batch(intervals,b,a,counts,matrix,components,device)
                weight=OUT/f'fold_{fold}_inner_{j}.pt'
                if weight.exists():
                    saved=torch.load(weight,weights_only=True);model=lm.model_factory(train,'learned');model.load_state_dict(saved['state']);epoch=saved['epoch'];score=saved['score']
                else:
                    model,epoch,score=lm.train_with_validation(train,valid,'learned',settings['selected_l2'],config,seed+j)
                    torch.save({'state':model.state_dict(),'epoch':epoch,'score':score},weight)
                part,error=evaluate([it for it in intervals if it.user_id in b],components,valid,model)
                part.to_csv(path,index=False);write(meta,{'epoch':epoch,'validation_nll':score,'max_quadrature_hazard_error':error,'train_users':sorted(a),'validation_users':sorted(b),'test_users':sorted(test_users)})
                del train,valid,model
            inner_rows.append(part);print(f'fold {fold} inner {j} completed',flush=True)
        inner=pd.concat(inner_rows);assert not inner.duplicated(['user_id','horizon','mode']).any()
        scores=inner.groupby(['mode','horizon']).brier.mean().groupby('mode').mean().to_dict()
        chosen=min(['original','168','72','24','6'],key=lambda k:scores[k])
        record={'fold':fold,'selected_half_life':chosen,'validation_scores':scores,'original_selected_l2':settings['selected_l2']}
        write(OUT/f'fold_{fold}_selection.json',record);selection.append(record)
        path=OUT/f'fold_{fold}_outer.csv'
        if path.exists():part=pd.read_csv(path)
        else:
            batch=lm.build_batch(intervals,test_users,set(train_users),counts,matrix,components,device);models={};hashes={}
            for mode in ['learned','routine']:
                weight=HERE/f'results/ranking_extension/fold_{fold}_{mode}.pt';model=lm.model_factory(batch,mode)
                model.load_state_dict(torch.load(weight,weights_only=True,map_location='cpu'));models[mode]=model;hashes[mode]=hashlib.sha256(weight.read_bytes()).hexdigest()
            part,error=evaluate([it for it in intervals if it.user_id in test_users],components,batch,models['learned'],models['routine'])
            part.to_csv(path,index=False);write(OUT/f'fold_{fold}_outer_checks.json',{'weights_sha256':hashes,'max_quadrature_hazard_error':error})
        selected=part[part['mode']==chosen].copy();selected['mode']='selected';part=pd.concat([part,selected]);part['fold']=fold;all_outer.append(part)
        print(record,flush=True)
    frame=pd.concat(all_outer,ignore_index=True);frame.to_csv(OUT/'per_user_results.csv',index=False)
    old=json.loads((HERE/'results/kernel_diagnostics/lognormal/results.json').read_text());report=[]
    for horizon,part in frame.groupby('horizon'):
        table=part.pivot(index='user_id',columns='mode',values='brier');assert table.notna().all().all()
        for mode,key in [('routine','routine'),('original','learned')]:assert abs(table[mode].mean()-old['metrics'][f'brier_{horizon}h'][key])<1e-6
        item={'horizon':int(horizon),'users':len(table),'brier':table.mean().to_dict(),'selected_minus_original':diag.paired_bootstrap(table.selected.to_dict(),table.original.to_dict(),2000,config['seed']+horizon),'selected_minus_routine':diag.paired_bootstrap(table.selected.to_dict(),table.routine.to_dict(),2000,config['seed']+horizon),'calibration':part.groupby('mode')[['predicted','observed']].mean().to_dict('index')}
        report.append(item)
    write(OUT/'results.json',{'status':'complete','selection':selection,'metrics':report,'checks':checks,'confirmatory_payloads_parsed':0})
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
