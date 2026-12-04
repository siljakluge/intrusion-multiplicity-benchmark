#!/usr/bin/env python3
"""Post-training ICMCIS audit for the intrusion-multiplicity-benchmark repository.
No training, no changes to input runs. Run from repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score

TOLERANCES = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.015)
PRIMARY = 0.001
GROUPS = ('attack_correct', 'attack_missed', 'attack_contested',
          'benign_correct', 'benign_false_alarm', 'benign_contested')
ID_COLS = ['source_file', 'source_row', 'attack_type', 'y_true']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(a):
    return float(np.mean(a)) if len(a) else np.nan


def json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def identity_hash(meta):
    # Exact equality is additionally checked within the aggregate stage.
    return hashlib.sha256(meta[ID_COLS].to_csv(index=False).encode()).hexdigest()


def load_origin(run, expected_models):
    metrics = pd.read_csv(run / 'metrics.csv').sort_values('model_id').reset_index(drop=True)
    require(len(metrics) == expected_models and metrics.model_id.is_unique,
            f'{run}: expected {expected_models} distinct model IDs, got {len(metrics)}')
    require(set(['val_accuracy', 'val_macro_f1', 'accuracy', 'macro_f1']).issubset(metrics),
            f'{run}: missing required metrics')
    require(np.isfinite(metrics[['val_accuracy','val_macro_f1','accuracy','macro_f1']]).all().all(),
            f'{run}: non-finite saved metrics')
    with np.load(run / 'prepared_data.npz', allow_pickle=False) as data:
        y = data['y_test'].astype(np.int8)
    require(set(np.unique(y)) == {0, 1}, f'{run}: invalid binary labels')
    meta = pd.read_csv(run / 'metadata_test.csv', dtype={'source_file':str,'attack_type':str}, keep_default_na=False)
    require(set(ID_COLS[:-1]).issubset(meta), f'{run}: missing identity columns')
    require(len(meta) == len(y) and not meta.duplicated(['source_file','source_row']).any(),
            f'{run}: test identity mismatch or duplicate source-row IDs')
    meta['source_row'] = pd.to_numeric(meta.source_row, errors='raise').astype('int64')
    meta['y_true'] = y
    p, prob = [], []
    for row in metrics.itertuples():
        with np.load(run / 'predictions' / f'{row.model_id}.npz', allow_pickle=False) as z:
            pred = z['y_pred'].copy()
            probs = z['probs'].copy()
        require(pred.shape == (len(y),) and probs.shape == (len(y), 2), f'{row.model_id}: bad shape')
        require(np.isin(pred,[0,1]).all() and np.isfinite(probs).all() and
                (probs >= 0).all() and (probs <= 1).all() and np.allclose(probs.sum(1),1,atol=1e-5),
                f'{row.model_id}: invalid saved prediction or probabilities')
        require(np.array_equal(pred, probs.argmax(1)), f'{row.model_id}: prediction/probability mismatch')
        require(abs(fraction(pred == y)-row.accuracy) < 1e-7, f'{row.model_id}: saved accuracy mismatch')
        p.append(pred.astype(np.uint8)); prob.append(probs[:,1].astype(np.float32))
    return metrics, meta[ID_COLS], y, np.stack(p), np.stack(prob)


def select(scores, epsilon, feasible=None):
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if feasible is not None:
        valid &= np.asarray(feasible, dtype=bool)
    if not valid.any():
        return np.array([], dtype=int)
    return np.flatnonzero(valid & (scores >= np.max(scores[valid]) - epsilon - 1e-12))


def vote_info(matrix):
    n = len(matrix)
    votes = matrix.sum(0, dtype=np.int16)
    q = votes / n
    contested = (votes > 0) & (votes < n)
    # Exact pairwise disagreement: each sample contributes k*(M-k) disagreeing pairs.
    pair = float(np.mean(votes.astype(float)*(n-votes)) / (n*(n-1)/2)) if n > 1 else np.nan
    return votes, q, contested, pair


def classification(y, predicted):
    return {'accuracy':fraction(predicted == y), 'fnr':fraction(predicted[y==1]==0),
            'fpr':fraction(predicted[y==0]==1)}


def ece(y, p, bins=15):
    # Equal-width probability calibration error (attack probability, not max confidence).
    idx = np.minimum((p*bins).astype(int), bins-1)
    return sum(float((idx==b).mean()) * abs(float(y[idx==b].mean())-float(p[idx==b].mean()))
               for b in range(bins) if (idx==b).any())


def calibration(y, p):
    p64 = np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    return {'brier':float(np.mean((p-y)**2)), 'log_loss':float(-np.mean(y*np.log(p64)+(1-y)*np.log1p(-p64))),
            'ece_15':ece(y,p)}


def summarize_set(matrix, prob, y):
    n = len(matrix); votes,q,c,pair = vote_info(matrix)
    fn = (votes == 0) & (y == 1); fp = (votes == n) & (y == 0)
    majority = (2*votes >= n).astype(np.int8)  # predeclared tie-to-alert; report ties explicitly
    errors = majority != y
    row = {'n_selected':n, 'n_test':len(y), 'n_attacks':int((y==1).sum()), 'n_benign':int((y==0).sum()),
           'ambiguity':fraction(c), 'mean_conflict':fraction(np.minimum(q,1-q)),
           'pairwise_disagreement':pair, 'ties':int((2*votes==n).sum()),
           'unanimous_fn':int(fn.sum()), 'unanimous_fp':int(fp.sum()),
           'unanimous_fnr':fraction(fn[y==1]), 'unanimous_fpr':fraction(fp[y==0]),
           'unanimous_error_rate':fraction(fn|fp), 'majority_error_share_unanimous':
               float((fn|fp).sum()/errors.sum()) if errors.any() else np.nan,
           'mean_member_accuracy':float(np.mean(matrix==y)),
           'random_member_fnr':float(np.mean(1-q[y==1])), 'random_member_fpr':float(np.mean(q[y==0]))}
    for name,pred in [('majority_alert_tie',majority),('any_alert',(votes>0).astype(int)),
                      ('all_alert',(votes==n).astype(int))]:
        row.update({name+'_'+k:v for k,v in classification(y,pred).items()})
    # Upper bound under oracle repair of every contested decision, not a practical classifier.
    row['oracle_contested_review_accuracy'] = 1-row['unanimous_error_rate']
    row.update({'ensemble_'+k:v for k,v in calibration(y,prob.mean(0)).items()})
    return row, votes, fn, fp, c


def categories(y, votes, n):
    return np.select([(y==1)&(votes==n),(y==1)&(votes==0),(y==1),
                      (y==0)&(votes==0),(y==0)&(votes==n)], GROUPS[:5], default=GROUPS[5])


def stratified_samples(group, per_group, uniform, seed):
    rng=np.random.default_rng(seed)
    targeted=[]
    for g in GROUPS:
        ids=np.flatnonzero(group==g)
        targeted.extend(rng.choice(ids,min(len(ids),per_group),replace=False).tolist())
    uniform_ids=rng.choice(len(group),min(len(group),uniform),replace=False)
    ids=np.union1d(targeted,uniform_ids).astype(int)
    return ids,np.isin(ids,targeted),np.isin(ids,uniform_ids)


def device_and_loader(device_name, threads):
    import torch
    from idsmultiplicity.training import load_model
    torch.set_num_threads(threads)
    device=torch.device('cuda' if device_name=='auto' and torch.cuda.is_available() else
                        'cpu' if device_name=='auto' else device_name)
    require(device.type!='cuda' or torch.cuda.is_available(),'CUDA requested but unavailable')
    # Avoid reduced precision affecting decision boundaries. No training involved.
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    return torch,device,load_model


def logits(torch, model, x, device, batch_size):
    parts=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch_size):
            parts.append(model(torch.as_tensor(x[i:i+batch_size],dtype=torch.float32,device=device)).cpu().numpy())
    result=np.concatenate(parts)
    require(result.shape==(len(x),2) and np.isfinite(result).all(),'Invalid binary logits')
    return result


def core(run,out,args):
    metrics,meta,y,p,prob=load_origin(run,args.expected_models)
    out.mkdir(parents=True,exist_ok=True)
    (out/'core_manifest.json').unlink(missing_ok=True)
    if args.predictions_only:
        for f in ('validation_metrics.csv','margin_group_summary.csv'):(out/f).unlink(missing_ok=True)
    meta.to_csv(out/'test_identity.csv',index=False)
    selections=[('accuracy',metrics.val_accuracy.to_numpy(),None),('macro_f1',metrics.val_macro_f1.to_numpy(),None)]
    val_rows=[]; margins=None
    primary=select(metrics.val_accuracy,PRIMARY)
    if not args.predictions_only:
        torch,device,load_model=device_and_loader(args.device,args.threads)
        with np.load(run/'prepared_data.npz',allow_pickle=False) as z:
            xv=z['x_val']; yv=z['y_val'].astype(np.int8); xt=z['x_test']
        require(set(np.unique(yv))=={0,1},f'{run}: invalid validation labels')
        margin_rows=[]
        for i,row in enumerate(metrics.itertuples()):
            if i%10==0: print(f'  validation inference {i+1}/{len(metrics)}',flush=True)
            model=load_model(run/'models'/f'{row.model_id}.pt',device)
            pred=logits(torch,model,xv,device,args.batch_size).argmax(1)
            c=classification(yv,pred); rec=1-c['fnr']; ba=(rec+1-c['fpr'])/2
            vf1=float(f1_score(yv,pred,average='macro',zero_division=0))
            da=abs(c['accuracy']-row.val_accuracy); df=abs(vf1-row.val_macro_f1)
            require(max(da,df)<=args.parity_tolerance,
                    f'{row.model_id}: checkpoint validation metrics differ from stored metrics ({da:g}, {df:g}); inspect run provenance')
            val_rows.append({'model_id':row.model_id,'val_accuracy_recomputed':c['accuracy'],
                             'val_macro_f1_recomputed':vf1,'val_balanced_accuracy':ba,'val_attack_recall':rec,
                             'val_fpr':c['fpr'],'accuracy_abs_difference':da,'macro_f1_abs_difference':df})
            if i in primary:
                zz=logits(torch,model,xt,device,args.batch_size)
                pred_test=zz.argmax(1)
                mismatch=fraction(pred_test!=p[i]); val_rows[-1]['test_prediction_mismatch']=mismatch
                require(mismatch<=args.parity_tolerance,f'{row.model_id}: re-inferred test predictions differ ({mismatch:g})')
                margin_rows.append(zz[:,1]-zz[:,0])
            del model
        margins=np.stack(margin_rows)
        val=pd.DataFrame(val_rows); val.to_csv(out/'validation_metrics.csv',index=False)
        selections.append(('balanced_accuracy',val.val_balanced_accuracy.to_numpy(),None))
        for cap in args.fpr_caps:
            selections.append((f'recall_at_fpr_{cap:g}',val.val_attack_recall.to_numpy(),val.val_fpr.to_numpy()<=cap))
    sweep=[]; family=[]; members=[]; persistence={}; key_rows=[]; primary_stats=None
    attacks=meta.attack_type.astype(str).to_numpy()
    known=set(json.loads((run/'split_manifest.json').read_text()).get('training_attack_types',[]))
    unseen=(y==1)&~np.isin(attacks,list(known))
    for metric,scores,feasible in selections:
        for epsilon in args.tolerances:
            idx=select(scores,epsilon,feasible)
            key=f's{len(key_rows):03d}'
            key_rows.append({'key':key,'selection':metric,'epsilon':epsilon,'n_selected':len(idx)})
            record={'selection':metric,'epsilon':epsilon,'n_candidates':len(metrics),
                    'n_feasible':len(metrics) if feasible is None else int(feasible.sum()),'n_selected':len(idx)}
            if not len(idx):
                sweep.append({**record,'status':'no_feasible_model'}); continue
            stats,votes,fn,fp,c=summarize_set(p[idx],prob[idx],y)
            record.update(stats);record['status']='ok';record['best_validation_score']=float(np.max(scores[idx]));
            record['mean_selected_validation_score']=float(np.mean(scores[idx]));sweep.append(record)
            for i in idx:
                members.append({'selection':metric,'epsilon':epsilon,'model_id':metrics.model_id.iloc[i],
                                'comparison_block':metrics.comparison_block.iloc[i] if 'comparison_block' in metrics else '',
                                'validation_score':scores[i]})
            persistence[key]=np.stack([fn,fp,c]).astype(np.uint8)
            for typ in sorted(set(attacks)):
                mask=attacks==typ;a=mask&(y==1);b=mask&(y==0)
                family.append({'selection':metric,'epsilon':epsilon,'attack_type':typ,'n':int(mask.sum()),
                               'n_attacks':int(a.sum()),'n_benign':int(b.sum()),'n_unseen':int((unseen&mask).sum()),
                               'ambiguity':fraction(c[mask]),'unanimous_fnr':fraction(fn[a]),'unanimous_fpr':fraction(fp[b]),
                               'majority_fnr':fraction((2*votes[a]<len(idx))),'majority_fpr':fraction(2*votes[b]>=len(idx)),
                               'unanimous_fn':int(fn[mask].sum()),'unanimous_fp':int(fp[mask].sum())})
            if metric=='accuracy' and abs(epsilon-PRIMARY)<1e-12:
                primary_stats=(votes,idx)
    require(primary_stats is not None,'Primary epsilon=.001 must be included')
    votes,idx=primary_stats; q=votes/len(idx); group=categories(y,votes,len(idx))
    primary_members=metrics.model_id.iloc[idx].tolist()
    json_write(out/'primary_members.json',primary_members)
    sample={'sample_id':np.arange(len(y)), 'y_true':y,'attack_type':attacks,'group':group,
            'attack_vote_fraction':q,'conflict':np.minimum(q,1-q),'mean_attack_probability':prob[idx].mean(0)}
    if margins is not None:
        sample.update({'mean_abs_margin':np.abs(margins).mean(0),'abs_mean_margin':np.abs(margins.mean(0)),
                       'margin_sd':margins.std(0),'min_abs_margin':np.abs(margins).min(0)})
    sample_table=pd.DataFrame(sample);sample_table.to_csv(out/'primary_samples.csv',index=False)
    if margins is not None:
        margin_summary=[]
        for g in ('all','attack','benign',*GROUPS):
            mask=np.ones(len(y),dtype=bool)
            if g=='attack':mask=y==1
            elif g=='benign':mask=y==0
            elif g!='all':mask=group==g
            sub=sample_table.loc[mask]
            margin_summary.append({'group':g,'n':len(sub),'mean_abs_margin':sub.mean_abs_margin.mean(),
                'median_abs_margin':sub.mean_abs_margin.median(),'mean_margin_sd':sub.margin_sd.mean(),
                'rho_conflict_abs_margin':rank_corr(sub.conflict,sub.mean_abs_margin),
                'rho_conflict_margin_sd':rank_corr(sub.conflict,sub.margin_sd)})
        csv_write(out/'margin_group_summary.csv',margin_summary)
    # Compare oracle correction at the same review budget for disagreement vs
    # confidence (lower mean-probability certainty first). Tie-break by row ID.
    maj=(2*votes>=len(idx)).astype(np.int8);err=maj!=y
    budget=int(((votes>0)&(votes<len(idx))).sum());order=np.argsort(np.abs(prob[idx].mean(0)-.5),kind='stable')
    review=[]
    for name,mask in [('contested', (votes>0)&(votes<len(idx))),
                      ('low_probability_margin',np.isin(np.arange(len(y)),order[:budget]))]:
        review.append({'rule':name,'review_count':int(mask.sum()),'review_fraction':fraction(mask),
                       'majority_errors_caught':int((err&mask).sum()),'remaining_errors':int((err&~mask).sum()),
                       'oracle_review_accuracy':1-fraction(err&~mask),'fraction_errors_caught':fraction(mask[err])})
    csv_write(out/'review_comparison.csv',review)
    cal=[]
    for i in idx: cal.append({'model_id':metrics.model_id.iloc[i],**calibration(y,prob[i])})
    csv_write(out/'primary_member_calibration.csv',cal)
    # Calibration curve bins; descriptive on the held-out test set, no calibration fitting.
    ensemble=prob[idx].mean(0); bins=np.minimum((ensemble*15).astype(int),14)
    csv_write(out/'calibration_bins.csv',[{'bin':b,'n':int((bins==b).sum()),
        'mean_attack_probability':fraction(ensemble[bins==b]),'observed_attack_rate':fraction(y[bins==b])} for b in range(15)])
    csv_write(out/'sweep.csv',sweep);csv_write(out/'family.csv',family);csv_write(out/'members.csv',members)
    csv_write(out/'persistence_keys.csv',key_rows)
    np.savez_compressed(out/'persistence_masks.npz',**persistence)
    json_write(out/'core_manifest.json',{'run':str(run.resolve()),'identity_sha256':identity_hash(meta),
        'metrics_sha256':sha256(run/'metrics.csv'),'prepared_sha256':sha256(run/'prepared_data.npz'),
        'primary_epsilon':PRIMARY,'tolerances':args.tolerances,'predictions_only':args.predictions_only,
        'fpr_caps':args.fpr_caps,'parity_tolerance':args.parity_tolerance,'device':args.device,
        'tie_policy':'majority tie -> alert; pairwise disagreement undefined for singleton',
        'run_environment':json.loads((run/'environment.json').read_text()) if (run/'environment.json').exists() else None})
    print(f'  core complete: {len(idx)} primary members; {len(sweep)} sensitivity conditions',flush=True)


def as_two_outputs(values,n,d):
    if isinstance(values,(list,tuple)) and len(values)==2:
        a=np.stack(values,axis=-1)
    else:
        a=np.asarray(values)
        if a.shape==(2,n,d) and a.shape!=(n,d,2): a=np.moveaxis(a,0,-1)
    require(a.shape==(n,d,2),f'Unexpected DeepExplainer output shape {a.shape}; expected {(n,d,2)}')
    require(np.isfinite(a).all(),'Non-finite SHAP attributions')
    return a.astype(np.float32)


def rank_corr(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if len(a)<3 or len(np.unique(a))<2 or len(np.unique(b))<2: return np.nan
    return float(spearmanr(a,b).statistic)


def partial_rank(a,b,control):
    # Descriptive partial Spearman association, not a causal adjustment.
    a,b,control=map(np.asarray,(a,b,control))
    if len(a)<5 or len(np.unique(a))<2 or len(np.unique(b))<2: return np.nan
    design=np.column_stack([np.ones(len(a)),rankdata(control)])
    def resid(v):
        r=rankdata(v);return r-design@np.linalg.lstsq(design,r,rcond=None)[0]
    x,y=resid(a),resid(b)
    return float(np.corrcoef(x,y)[0,1]) if x.std()>1e-10 and y.std()>1e-10 else np.nan


def persistent_samples(out_root, origins, n_per_group, seed):
    dirs=[out_root/f'origin_seed{o}' for o in origins]
    first=pd.read_csv(dirs[0]/'test_identity.csv',keep_default_na=False)
    masks=[]
    for d in dirs:
        require(first.equals(pd.read_csv(d/'test_identity.csv',keep_default_na=False)),
                'Cannot sample persistent failures: test identities differ')
        keys=pd.read_csv(d/'persistence_keys.csv')
        k=keys[(keys.selection=='accuracy')&np.isclose(keys.epsilon,PRIMARY)]
        require(len(k)==1 and k.iloc[0].n_selected>0,'Missing primary persistence masks')
        with np.load(d/'persistence_masks.npz',allow_pickle=False) as z:masks.append(z[k.iloc[0].key][:2].astype(bool))
    persistent=np.logical_and.reduce(masks,axis=0)
    rng=np.random.default_rng(seed+2);chosen=[]
    for mask in persistent:
        candidates=np.flatnonzero(mask)
        chosen.append(rng.choice(candidates,min(len(candidates),n_per_group),replace=False))
    return persistent,np.union1d(*chosen).astype(int)


def shap_stage(run,out,args,persistent,persistent_ids):
    import shap
    require((out/'core_manifest.json').exists(),f'{out}: execute core stage first')
    manifest=json.loads((out/'core_manifest.json').read_text())
    require(manifest['metrics_sha256']==sha256(run/'metrics.csv') and
            manifest['prepared_sha256']==sha256(run/'prepared_data.npz'), 'Core input changed; rerun core')
    ids_models=json.loads((out/'primary_members.json').read_text())
    if len(ids_models)<2:
        print('  SHAP skipped: primary set is a singleton; multiplicity undefined',flush=True)
        return
    table=pd.read_csv(out/'primary_samples.csv',keep_default_na=False)
    group=table.group.to_numpy()
    initial_ids,t,u=stratified_samples(group,args.shap_per_group,args.uniform_samples,args.seed)
    ids=np.union1d(initial_ids,persistent_ids).astype(int)
    targeted=np.isin(ids,initial_ids[t]);uniform=np.isin(ids,initial_ids[u]);persistent_selected=np.isin(ids,persistent_ids)
    require(len(ids)>0,'No explanation samples')
    with np.load(run/'prepared_data.npz',allow_pickle=False) as z:
        rng=np.random.default_rng(args.seed+1)
        bg_ids=np.sort(rng.choice(len(z['y_train']),min(len(z['y_train']),args.background),replace=False))
        bg=z['x_train'][bg_ids]; x=z['x_test'][ids]
    names=pd.read_csv(run/'feature_names.csv').feature.astype(str).tolist()
    require(len(names)==x.shape[1],'Feature count mismatch')
    torch,device,load_model=device_and_loader(args.device,args.threads)
    dest=out/'shap_targeted';dest.mkdir(exist_ok=True)
    cache=dest/'cache';cache.mkdir(exist_ok=True)
    spec={'models':ids_models,'checkpoint_sha256':{m:sha256(run/'models'/f'{m}.pt') for m in ids_models},
          'prepared_sha256':manifest['prepared_sha256'],'metrics_sha256':manifest['metrics_sha256'],
          'sample_ids':ids.tolist(),'targeted':targeted.tolist(),'uniform':uniform.tolist(),
          'persistent_selected':persistent_selected.tolist(),'persistent_fn':persistent[0,ids].tolist(),
          'persistent_fp':persistent[1,ids].tolist(),'persistence_origins':args.origins,'background_ids':bg_ids.tolist(),
          'features':names,'shap_version':shap.__version__,'torch_version':torch.__version__,
          'device':str(device),'seed':args.seed,'shap_per_group':args.shap_per_group,'uniform_samples':args.uniform_samples,
          'background':args.background,'max_additivity_error':args.max_additivity_error}
    path=dest/'manifest.json'
    if path.exists():
        require(json.loads(path.read_text())==spec,f'{dest}: SHAP settings/input changed; use a new output directory or move the old shap_targeted directory')
    else: json_write(path,spec)
    xb=torch.as_tensor(bg,dtype=torch.float32,device=device)
    attribution=[]; margin_list=[]; checks=[]
    for i,m in enumerate(ids_models):
        print(f'  SHAP {i+1}/{len(ids_models)}: {m}',flush=True)
        f=cache/f'{m}.npz'
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                a=z['attribution'];zz=z['logits'];resid=z['residual']
        else:
            model=load_model(run/'models'/f'{m}.pt',device)
            explainer=shap.DeepExplainer(model,xb)
            # The built-in check is bypassed only to perform the explicit per-output
            # residual audit below; no failed attribution is silently accepted.
            a_parts=[]
            for j in range(0,len(x),args.shap_batch):
                xx=torch.as_tensor(x[j:j+args.shap_batch],dtype=torch.float32,device=device)
                vals=explainer.shap_values(xx,check_additivity=False)
                a_parts.append(as_two_outputs(vals,len(xx),x.shape[1]))
            a=np.concatenate(a_parts)
            zz=logits(torch,model,x,device,args.batch_size)
            base=logits(torch,model,bg,device,args.batch_size).mean(0)
            resid=zz-base-a.astype(np.float64).sum(1)
            require(np.isfinite(resid).all() and np.abs(resid).max()<=args.max_additivity_error,
                    f'{m}: DeepSHAP additivity failed (max residual {np.abs(resid).max():.6g}); inspect explainer/activation, do not suppress')
            tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,attribution=a,logits=zz,residual=resid);tmp.replace(f)
            del explainer,model
        require(a.shape==(len(ids),len(names),2) and zz.shape==(len(ids),2) and resid.shape==(len(ids),2)
                and np.isfinite(a).all() and np.isfinite(zz).all() and np.isfinite(resid).all()
                and np.abs(resid).max()<=args.max_additivity_error, f'{m}: invalid SHAP cache')
        attribution.append(a);margin_list.append(zz[:,1]-zz[:,0])
        checks.append({'model_id':m,'max_abs_residual':float(np.abs(resid).max()),
                       'mean_abs_residual':float(np.abs(resid).mean()),'p99_abs_residual':float(np.quantile(np.abs(resid),.99))})
    stack=np.stack(attribution);margins=np.stack(margin_list)
    local=table.iloc[ids].copy();local['targeted']=targeted;local['uniform']=uniform
    local['persistent_selected']=persistent_selected;local['persistent_fn']=persistent[0,ids];local['persistent_fp']=persistent[1,ids]
    local['shap_mean_abs_margin']=np.abs(margins).mean(0)
    local['shap_margin_sd']=margins.std(0)
    rows=[];features=[];global_pairs=[]
    for output,phi in [('attack_logit',stack[:,:,:,1]),('margin',stack[:,:,:,1]-stack[:,:,:,0])]:
        # L1 normalizing each model/sample controls attribution magnitude; zero vectors stay zero.
        norm=np.sum(np.abs(phi),axis=2,keepdims=True)
        normphi=np.divide(phi,norm,out=np.zeros_like(phi),where=norm>0)
        for variant,v in [('raw',phi),('l1_normalized',normphi)]:
            var=v.var(0).mean(1); signs=(v>0).mean(0); instability=np.minimum(signs,1-signs).mean(1)
            local[f'{output}_{variant}_variance']=var
            local[f'{output}_{variant}_sign_instability']=instability
            for sampling,sample_mask in [('targeted',targeted),('uniform',uniform),('persistent',persistent_selected)]:
                for g in ('all','attack','benign','contested',*GROUPS):
                    mask=sample_mask.copy()
                    if g=='attack':mask &= local.y_true.to_numpy()==1
                    elif g=='benign':mask &= local.y_true.to_numpy()==0
                    elif g=='contested':mask &= local.conflict.to_numpy()>0
                    elif g!='all':mask &= local.group.to_numpy()==g
                    sub=local.loc[mask]
                    if len(sub)==0:
                        rows.append({'output':output,'variant':variant,'sampling':sampling,'group':g,'n':0});continue
                    rows.append({'output':output,'variant':variant,'sampling':sampling,'group':g,'n':len(sub),
                                 'mean_variance':float(var[mask].mean()),'median_variance':float(np.median(var[mask])),
                                 'mean_sign_instability':float(instability[mask].mean()),
                                 'mean_abs_margin':float(sub.shap_mean_abs_margin.mean()),
                                 'rho_conflict_variance':rank_corr(sub.conflict,var[mask]),
                                 'rho_margin_variance':rank_corr(sub.shap_mean_abs_margin,var[mask]),
                                 'partial_rho_conflict_variance_given_margin':partial_rank(sub.conflict,var[mask],sub.shap_mean_abs_margin)})
                    if g in GROUPS and sampling in ('targeted','persistent'):
                        vv=v[:,mask,:]
                        avg_abs=np.abs(vv).mean((0,1)); avg_signed=vv.mean((0,1)); variance=vv.var(0).mean(0)
                        for k,name in enumerate(names):
                            features.append({'output':output,'variant':variant,'sampling':sampling,'group':g,'n':len(sub),'feature':name,
                                             'mean_abs_shap':avg_abs[k],'mean_signed_shap':avg_signed[k],
                                             'mean_across_model_variance':variance[k]})
                # Global attribution agreement based only on the indicated sample population.
                if sample_mask.any():
                    imp=np.abs(v[:,sample_mask,:]).mean(1);k=min(20,len(names));ranking=np.argsort(-imp,axis=1)[:,:k]
                    for i,j in combinations(range(len(imp)),2):
                        denom=np.linalg.norm(imp[i])*np.linalg.norm(imp[j]);a,b=set(ranking[i]),set(ranking[j])
                        global_pairs.append({'output':output,'variant':variant,'sampling':sampling,
                                             'model_a':ids_models[i],'model_b':ids_models[j],
                                             'cosine_distance':float(1-imp[i]@imp[j]/denom) if denom else np.nan,
                                             'top20_jaccard':len(a&b)/len(a|b)})
    local.to_csv(dest/'local.csv',index=False)
    csv_write(dest/'summary.csv',rows);csv_write(dest/'feature_summary.csv',features)
    csv_write(dest/'global_pairs.csv',global_pairs);csv_write(dest/'additivity.csv',checks)
    csv_write(dest/'sampling_counts.csv',[{'group':g,'available':int((group==g).sum()),
        'targeted':int(((local.group==g)&local.targeted).sum()),'uniform':int(((local.group==g)&local.uniform).sum()),
        'persistent_selected':int(((local.group==g)&local.persistent_selected).sum())} for g in GROUPS])
    print(f'  SHAP complete: {len(ids)} unique observations; {len(ids_models)} models',flush=True)


def raw_audit(run,out,args):
    from idsmultiplicity.datasets import NSL_COLUMNS, _to_binary
    cfg=json.loads((run/'config.resolved.json').read_text())['dataset']
    manifest=json.loads((run/'split_manifest.json').read_text())
    require(manifest.get('method')=='official','Raw audit currently supports official splits only')
    require(cfg.get('max_rows_per_file') is None,'Raw audit expects uncapped source files')
    root=Path(cfg['root']).expanduser();override=Path(args.raw_root).expanduser() if args.raw_root else None
    features=manifest['feature_columns'];num=manifest.get('numeric_columns',[])
    from idsmultiplicity.datasets import LEAKY_NAMES
    forbidden=[c for c in features if c.strip().casefold() in LEAKY_NAMES or c in cfg.get('drop_columns',[])]
    require(not forbidden,f'Unexpected excluded predictor columns: {forbidden}')
    raw_parts=[];files=[];official={'train':set(),'test':set()}
    # Both original CSVs are read, using the same schema conventions as the loader.
    for split in ('train','test'):
        for recorded in manifest[f'{split}_files']:
            original=Path(recorded)
            try: rel=original.relative_to(root).as_posix()
            except ValueError: rel=original.name
            file=override/rel if override else original
            require(file.is_file(),f'Missing raw file {file}; use --raw-root /path/to/dataset')
            info=next((x for x in manifest.get('raw_files',[]) if x['path']==recorded),None)
            if info:require(file.stat().st_size==info['size'],f'{file}: size differs from run manifest')
            kwargs={'low_memory':False}
            if cfg['dataset']=='nsl_kdd':kwargs.update(names=NSL_COLUMNS,header=None)
            official[split].add(rel)
            frame=pd.read_csv(file,**kwargs);frame.columns=frame.columns.str.strip()
            frame=_to_binary(frame,cfg);frame['source_file']=rel;frame['source_row']=np.arange(len(frame))
            raw_parts.append(frame[features+['source_file','source_row','__target','__attack_type']])
            files.append({'source_file':rel,'official_split':split,'n_rows':len(frame),'sha256':sha256(file)})
    raw=pd.concat(raw_parts,ignore_index=True);raw['__attack_type']=raw['__attack_type'].astype(str)
    # Hash parsed feature values before imputation/scaling/one-hot encoding.
    # A 64-bit hash is a duplicate screening mechanism, not proof of capture independence.
    # Concatenation first ensures consistent dtypes across source files.
    for c in num: raw[c]=pd.to_numeric(raw[c],errors='coerce')
    raw['feature_hash']=pd.util.hash_pandas_object(raw[features],index=False).to_numpy()
    raw=raw.set_index(['source_file','source_row'],verify_integrity=True)
    parts={};identities={};label_rows=[]
    with np.load(run/'prepared_data.npz',allow_pickle=False) as z:
        for split in ('train','val','test'):
            meta=pd.read_csv(run/f'metadata_{split}.csv',dtype={'source_file':str,'attack_type':str},keep_default_na=False)
            require(set(meta.source_file).issubset(official['test' if split=='test' else 'train']),f'{split}: not drawn from expected official files')
            key=pd.MultiIndex.from_frame(meta[['source_file','source_row']]);require(key.is_unique,f'{split}: duplicate source identity')
            require(key.isin(raw.index).all(),f'{split}: unknown raw source rows')
            r=raw.loc[key];y=z['y_'+split]
            require(np.array_equal(r['__target'].to_numpy(),y),f'{split}: raw/prepared label mismatch')
            require(np.array_equal(r['__attack_type'].to_numpy(),meta.attack_type.to_numpy()),f'{split}: subtype mismatch')
            parts[split]=r[['feature_hash','__target']].reset_index(drop=True);identities[split]=key
            for (typ,label),count in meta.assign(y=y).groupby(['attack_type','y']).size().items():
                label_rows.append({'split':split,'attack_type':typ,'y':label,'n':int(count)})
    require(sum(len(k) for k in identities.values())==len(raw),'Official split is not fully covered by run metadata')
    rows=[]
    for s,a in parts.items():
        h=a.feature_hash;group=a.groupby('feature_hash')['__target'].nunique()
        rows.append({'split':s,'n':len(a),'n_distinct_feature_hashes':int(h.nunique()),
                     'rows_in_duplicate_groups':int(h.duplicated(keep=False).sum()),'duplicate_excess_rows':int(h.duplicated().sum()),
                     'conflicting_label_hash_groups':int((group>1).sum()),
                     'rows_in_conflicting_label_groups':int(h.isin(group.index[group>1]).sum())})
    overlap=[]
    for left,right in [('train','val'),('train','test'),('val','test'),('train+val','test')]:
        a=pd.concat([parts['train'],parts['val']]) if left=='train+val' else parts[left]
        b=parts[right];ia=identities['train'].append(identities['val']) if left=='train+val' else identities[left]
        source_overlap=len(ia.intersection(identities[right]));require(source_overlap==0,f'Actual source-row leakage: {left} / {right}')
        same=pd.MultiIndex.from_frame(b[['feature_hash','__target']]).isin(pd.MultiIndex.from_frame(a[['feature_hash','__target']]))
        opposite=b.copy();opposite['__target']=1-opposite['__target']
        conflict=pd.MultiIndex.from_frame(opposite[['feature_hash','__target']]).isin(pd.MultiIndex.from_frame(a[['feature_hash','__target']]))
        shared=b.feature_hash.isin(a.feature_hash)
        overlap.append({'reference':left,'evaluated':right,'n_evaluated':len(b),'source_identity_overlap':source_overlap,
                        'rows_matching_reference_feature_hash':int(shared.sum()),'fraction_matching_reference':fraction(shared),
                        'rows_matching_same_label':int(same.sum()),'rows_matching_opposite_label':int(conflict.sum())})
    dest=out/'raw_audit';dest.mkdir(parents=True,exist_ok=True)
    csv_write(dest/'source_files.csv',files);csv_write(dest/'within_split.csv',rows);csv_write(dest/'between_splits.csv',overlap)
    csv_write(dest/'label_distribution.csv',label_rows)
    if (out/'primary_samples.csv').exists():
        table=pd.read_csv(out/'primary_samples.csv',keep_default_na=False)
        require(np.array_equal(table.y_true.to_numpy(),parts['test']['__target'].to_numpy()),'Raw/core test labels differ')
        matched=parts['test'].feature_hash.isin(parts['train'].feature_hash).to_numpy()
        rows=[]
        for name,mask in [('matches_training_feature_hash',matched),('no_training_feature_hash_match',~matched)]:
            a=mask&(table.y_true.to_numpy()==1);b=mask&(table.y_true.to_numpy()==0)
            pred=table.attack_vote_fraction.to_numpy();miss=pred==0;alarm=pred==1
            rows.append({'test_subset':name,'n':int(mask.sum()),'n_attacks':int(a.sum()),'n_benign':int(b.sum()),
                         'unanimous_fnr':fraction(miss[a]),'unanimous_fpr':fraction(alarm[b]),
                         'majority_fnr':fraction(pred[a]<.5),'majority_fpr':fraction(pred[b]>=.5),
                         'ambiguity':fraction((pred[mask]>0)&(pred[mask]<1))})
        csv_write(dest/'performance_by_overlap.csv',rows)
    json_write(dest/'notes.json',{'features':features,'method':'64-bit parsed predictor-row hash screening, not capture/session isolation',
        'checks':'Source IDs, binary labels, attack categories and manifest byte sizes verified; source SHA256 recorded now, not claimed to have been recorded at training.',
        'caveat':'Repeated feature vectors may be legitimate repeated observations. No deduplication or retraining is performed.'})
    print('  raw audit complete',flush=True)


def aggregate(out_root,origins):
    out=out_root/'aggregate';out.mkdir(parents=True,exist_ok=True)
    dirs=[out_root/f'origin_seed{o}' for o in origins]
    for d in dirs:require((d/'core_manifest.json').exists(),f'Missing core results: {d}')
    for f in ('sweep.csv','family.csv','members.csv','validation_metrics.csv','primary_member_calibration.csv','calibration_bins.csv','margin_group_summary.csv','review_comparison.csv',
              'shap_targeted/summary.csv','shap_targeted/feature_summary.csv','shap_targeted/sampling_counts.csv',
              'shap_targeted/additivity.csv','shap_targeted/global_pairs.csv','raw_audit/within_split.csv','raw_audit/between_splits.csv','raw_audit/label_distribution.csv','raw_audit/source_files.csv','raw_audit/performance_by_overlap.csv'):
        tables=[]
        for o,d in zip(origins,dirs):
            if (d/f).exists():
                frame=pd.read_csv(d/f);frame.insert(0,'origin',o);tables.append(frame)
        if tables:pd.concat(tables,ignore_index=True).to_csv(out/f.replace('/','_'),index=False)
    sweep=pd.read_csv(out/'sweep.csv');ok=sweep[sweep.status=='ok'];summary=[]
    for (metric,eps),g in sweep.groupby(['selection','epsilon']):
        gg=g[g.status=='ok'];record={'selection':metric,'epsilon':eps,'n_origins':len(g),'n_feasible_origins':len(gg)}
        for col in gg.select_dtypes(include='number').columns:
            if col in ('origin','epsilon'):continue
            v=gg[col].dropna();record.update({col+'_mean':v.mean(),col+'_sd':v.std(ddof=1),col+'_n':len(v)})
        summary.append(record)
    csv_write(out/'sweep_origin_summary.csv',summary)
    # Exact ordered identity comparison, rather than assuming equal row counts.
    first=pd.read_csv(dirs[0]/'test_identity.csv',keep_default_na=False)
    for d in dirs[1:]:require(first.equals(pd.read_csv(d/'test_identity.csv',keep_default_na=False)),
                             f'{d}: test sample identities differ, persistence undefined')
    y=first.y_true.to_numpy();types=first.attack_type.to_numpy();pers=[];pers_family=[];freq=[]
    key_frames=[pd.read_csv(d/'persistence_keys.csv') for d in dirs]
    for (metric,eps),g in ok.groupby(['selection','epsilon']):
        masks=[]
        for d,kf in zip(dirs,key_frames):
            row=kf[(kf.selection==metric)&np.isclose(kf.epsilon,eps)]
            if len(row)!=1 or not row.iloc[0].n_selected:continue
            with np.load(d/'persistence_masks.npz',allow_pickle=False) as z:masks.append(z[row.iloc[0].key])
        if len(masks)!=len(dirs):
            pers.append({'selection':metric,'epsilon':eps,'n_origins':len(masks),'status':'not_feasible_in_all_origins'});continue
        count=np.stack(masks).sum(0);n=len(masks)
        pers.append({'selection':metric,'epsilon':eps,'n_origins':n,'status':'ok',
                     'persistent_fn':int((count[0]==n).sum()),'persistent_fp':int((count[1]==n).sum()),
                     'persistent_fnr':fraction(count[0,y==1]==n),'persistent_fpr':fraction(count[1,y==0]==n),
                     'ever_unanimous_fn':int((count[0]>0).sum()),'ever_unanimous_fp':int((count[1]>0).sum()),
                     'persistent_conflict':int((count[2]==n).sum()),'ever_conflict':int((count[2]>0).sum())})
        for typ in sorted(set(types)):
            mask=types==typ; a=mask&(y==1);b=mask&(y==0)
            pers_family.append({'selection':metric,'epsilon':eps,'attack_type':typ,'n':int(mask.sum()),
                'n_attacks':int(a.sum()),'n_benign':int(b.sum()),'persistent_fn':int((count[0,mask]==n).sum()),
                'persistent_fp':int((count[1,mask]==n).sum()),'persistent_fnr':fraction(count[0,a]==n),
                'persistent_fpr':fraction(count[1,b]==n),'persistent_conflict':int((count[2,mask]==n).sum())})
        for k in range(n+1):
            freq.append({'selection':metric,'epsilon':eps,'n_origins_with_event':k,'fn_attack_count':int((count[0,y==1]==k).sum()),
                         'fp_benign_count':int((count[1,y==0]==k).sum()),'conflict_count':int((count[2]==k).sum())})
    csv_write(out/'persistence.csv',pers);csv_write(out/'persistence_family.csv',pers_family);csv_write(out/'persistence_frequency.csv',freq)
    json_write(out/'aggregate_manifest.json',{'origins':origins,'identity_sha256':identity_hash(first),
        'n_test':len(first),'note':'Mean and sample SD over origins, conditional on the common test set; not independent model pairs or population confidence intervals.',
        'shap_origins':[o for o,d in zip(origins,dirs) if (d/'shap_targeted/summary.csv').exists()],
        'raw_audit_origins':[o for o,d in zip(origins,dirs) if (d/'raw_audit/notes.json').exists()]})
    print(f'Aggregate reports: {out}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True,help='Directory containing origin_seed1, ...')
    parser.add_argument('--out-dir',type=Path,required=True,help='NEW report directory; never use a training run directory')
    parser.add_argument('--origins',type=int,nargs='+',default=list(range(1,11)))
    parser.add_argument('--stage',choices=['core','shap','raw','aggregate','all'],default='all')
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--expected-models',type=int,default=63)
    parser.add_argument('--tolerances',type=float,nargs='+',default=list(TOLERANCES))
    parser.add_argument('--fpr-caps',type=float,nargs='+',default=[.05,.10])
    parser.add_argument('--parity-tolerance',type=float,default=.001)
    parser.add_argument('--batch-size',type=int,default=4096)
    parser.add_argument('--predictions-only',action='store_true',help='Core only: skip checkpoint inference, balanced accuracy, recall selection and exact margins')
    parser.add_argument('--shap-per-group',type=int,default=128)
    parser.add_argument('--uniform-samples',type=int,default=128)
    parser.add_argument('--persistent-per-group',type=int,default=128,help='Additional common persistent missed attacks and false alarms per dataset; same identities in all origins')
    parser.add_argument('--background',type=int,default=64)
    parser.add_argument('--shap-batch',type=int,default=64)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--max-additivity-error',type=float,default=.01)
    parser.add_argument('--raw-root',help='Optional replacement root for original dataset files')
    args=parser.parse_args();args.origins=sorted(set(args.origins));args.tolerances=sorted(set(args.tolerances))
    require(all(x>0 for x in [args.threads,args.expected_models,args.batch_size,args.shap_per_group,args.background,args.shap_batch]),'Counts must be positive')
    require(args.uniform_samples>=0 and args.persistent_per_group>=0 and all(0<=x<=1 for x in args.fpr_caps+args.tolerances),'Invalid sample size, tolerance or FPR cap')
    require(PRIMARY in args.tolerances,'Include primary tolerance .001')
    require(not args.predictions_only or args.stage=='core','--predictions-only is for core stage only')
    r=args.run_root.resolve();o=args.out_dir.resolve()
    require(r!=o and r not in o.parents and o not in r.parents,'Keep report directory separate from the training directory')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for origin in args.origins:
        run=args.run_root/f'origin_seed{origin}';out=args.out_dir/f'origin_seed{origin}'
        if args.stage=='aggregate':continue
        require(run.is_dir(),f'Missing run directory {run}')
        print(f'Origin {origin}: {args.stage}',flush=True)
        if args.stage in ('core','all'):core(run,out,args)
        if args.stage in ('raw','all'):raw_audit(run,out,args)
    if args.stage in ('shap','all'):
        persistent,chosen=persistent_samples(args.out_dir,args.origins,args.persistent_per_group,args.seed)
        for origin in args.origins:
            print(f'Origin {origin}: targeted SHAP',flush=True)
            shap_stage(args.run_root/f'origin_seed{origin}',args.out_dir/f'origin_seed{origin}',args,persistent,chosen)
    if args.stage in ('core','all','aggregate','shap'):aggregate(args.out_dir,args.origins)
    json_write(args.out_dir/f'execution_{args.stage}.json',{'args':vars(args),'python':sys.version,'platform':platform.platform(),
        'script_sha256':sha256(Path(__file__)), 'repository_commit':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()})


if __name__=='__main__':main()
