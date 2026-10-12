"""Independent metric/threshold/cohort checks and serialization reproduction."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, precision_recall_curve, auc
import run_experiment as experiment


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    manifest=json.loads((run/'manifest_local.json').read_text(encoding='utf-8'))
    assert experiment.sha256(experiment.ROOT/'run_experiment.py')==manifest['code_SHA256']
    groups=defaultdict(list)
    for row in read(run/'predictions_local.csv'):
        groups[row['model'],row['part']].append(row)
    identities={}
    for key,rows in groups.items():
        current=[(r['company_code'],r['prediction_date'],r['label']) for r in rows]
        assert len(current)==len(set(current))
        if key[1] in identities:
            assert identities[key[1]]==current
        identities[key[1]]=current
    metrics=read(run/'metrics.csv')
    for row in metrics:
        rows=groups[row['model'],row['part']]
        y=np.array([int(r['label']) for r in rows])
        p=np.array([float(r['score']) for r in rows])
        threshold=float(row['threshold'])
        pred=p>=threshold
        pr,re,_=precision_recall_curve(y,p)
        values={'ROC_AUC':roc_auc_score(y,p),'AP':average_precision_score(y,p),
                'Precision':precision_score(y,pred,zero_division=0),'Recall':recall_score(y,pred,zero_division=0),
                'F1':f1_score(y,pred,zero_division=0),'PR_AUC_trapezoid':auc(re,pr),
                'TP':int(((y==1)&pred).sum()),'FP':int(((y==0)&pred).sum()),
                'TN':int(((y==0)&~pred).sum()),'FN':int(((y==1)&~pred).sum())}
        for field,value in values.items():
            assert abs(float(row[field])-value)<=1e-12,(row['model'],row['part'],field)
        validation=groups[row['model'],'validation']
        vy=np.array([int(r['label']) for r in validation])
        vp=np.array([float(r['score']) for r in validation])
        if row['threshold_rule']=='validation_max_F1':
            order=np.argsort(-vp,kind='stable')
            ends=np.r_[np.flatnonzero(vp[order][:-1]!=vp[order][1:]),len(vp)-1]
            fs=2*np.cumsum(vy[order])[ends]/(ends+1+vy.sum())
            assert threshold==vp[order][ends[np.argmax(fs)]]
        else:
            assert int(((vp>=threshold)&(vy==0)).sum())<=int(np.floor(.01*(vy==0).sum()))
    eligible=[r for r in metrics if r['part']=='validation' and r['threshold_rule']=='validation_max_F1' and r['model']!='PermutedGraphSAGE']
    assert max(eligible,key=lambda r:float(r['AP']))['model']==manifest['selected_model']
    prepared=np.load(run/'prepared_local.npz')
    x,y,years,complete=prepared['x'],prepared['y'],prepared['years'],prepared['complete']
    edges,perm=prepared['edges'],prepared['permuted_edges']
    assert np.all(years[edges[0]]==years[edges[1]]) and np.all(years[perm[0]]==years[perm[1]])
    assert np.all(edges[0]!=edges[1]) and np.all(perm[0]!=perm[1])
    assert np.all(complete[edges[0]]&complete[edges[1]])
    for axis in (0,1):
        np.testing.assert_array_equal(np.bincount(edges[axis],minlength=len(x)),np.bincount(perm[axis],minlength=len(x)))
    # Independently recompute distances for a deterministic sample of receivers.
    rng=np.random.default_rng(17)
    targets=np.flatnonzero(np.bincount(edges[1],minlength=len(x))>0)
    for i in rng.choice(targets,min(100,len(targets)),replace=False):
        candidates=np.flatnonzero(complete&(years==years[i]))
        distances=np.sum((x[candidates]-x[i])**2,axis=1)
        distances[candidates==i]=np.inf
        expected=candidates[np.argsort(distances,kind='stable')[:manifest['config']['k_neighbors']]]
        actual=edges[0,edges[1]==i]
        assert np.array_equal(actual,expected)
    neighbors={'MLP':x,'FinancialGraphSAGE':experiment.neighbor_mean(x,edges),'PermutedGraphSAGE':experiment.neighbor_mean(x,perm)}
    reproduction=[]
    for name in manifest['config']['models']:
        predictions=[]
        for seed in manifest['config']['seeds']:
            if name=='RandomForest':
                model=joblib.load(run/f'{name}_{seed}.joblib')['model']
                predictions.append(model.predict_proba(x)[:,1])
            else:
                checkpoint=torch.load(run/f'{name}_{seed}.pt',weights_only=False)
                net=experiment.OneLayer(x.shape[1],checkpoint['hidden']).eval()
                net.load_state_dict(checkpoint['state'])
                with torch.no_grad():
                    predictions.append(torch.sigmoid(net(torch.tensor(x,dtype=torch.float32),torch.tensor(neighbors[name],dtype=torch.float32))).double().numpy())
        mean=np.mean(predictions,axis=0)
        for part in ['validation','test']:
            saved=np.array([float(r['score']) for r in groups[name,part]])
            maximum=float(np.max(np.abs(mean[prepared[f'{part}_ids']]-saved)))
            assert maximum<=1e-12,(name,part,maximum)
            reproduction.append({'model':name,'part':part,'max_score_difference':maximum})
    experiment.write_csv(run/'reload_checks.csv',reproduction)
    result={'metric_rows_verified':len(metrics),'models_reloaded':12,'cohorts_equal':True,'thresholds_verified':True,
            'AUC_AP_precision_recall_f1_confusion_match':True,'nearest_neighbor_receivers_independently_checked':100,
            'degree_preserved':True,'same_year_edges':True,'ensemble_scores_reproduced':True,'selection_validation_only':True}
    (run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
