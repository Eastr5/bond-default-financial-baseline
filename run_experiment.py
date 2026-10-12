"""One financial-only baseline experiment; all row-level artifacts stay local."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             roc_curve, auc, confusion_matrix, matthews_corrcoef)
from sklearn.metrics.pairwise import euclidean_distances
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    assert rows
    with Path(path).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def load_data(path, config):
    aliases = {'view': '视图', 'company_code': 'CompanyCode', 'prediction_date': '预测日',
               'supervised': '监督节点', 'label': '标签'}
    years_allowed = set(config['train_years'] + config['validation_years'] + config['test_years'])
    rows = []
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for original in csv.DictReader(handle):
            row = {key: original.get(key, original.get(alias, '')) for key, alias in aliases.items()}
            if row['view'] != config['view'] or row['supervised'] != '1':
                continue
            if int(row['prediction_date'][:4]) not in years_allowed:
                continue
            assert row['label'] in ('0', '1')
            row.update({field: original[field] for field in config['features']})
            rows.append(row)
    rows.sort(key=lambda r: (r['prediction_date'], 0 if r['company_code'].isdigit() else 1,
                             int(r['company_code']) if r['company_code'].isdigit() else r['company_code']))
    assert len({(r['company_code'], r['prediction_date']) for r in rows}) == len(rows)
    raw = np.array([[float(r[f]) if r[f] != '' else np.nan for f in config['features']] for r in rows])
    assert not np.isinf(raw).any()
    y = np.array([int(r['label']) for r in rows], dtype=np.int64)
    years = np.array([int(r['prediction_date'][:4]) for r in rows])
    masks = {part: np.flatnonzero(np.isin(years, config[key])) for part, key in
             [('train', 'train_years'), ('validation', 'validation_years'), ('test', 'test_years')]}
    for part, ids in masks.items():
        assert [len(ids), int(y[ids].sum())] == config['expected_counts'][part], (part, len(ids), int(y[ids].sum()))
    return rows, raw, y, years, masks


def preprocess(raw, train, quantiles):
    low, high = np.nanquantile(raw[train], quantiles, axis=0)
    clipped = np.clip(raw, low, high)
    median = np.nanmedian(clipped[train], axis=0)
    assert np.isfinite(median).all()
    filled = np.where(np.isfinite(raw), clipped, median)
    mean, sd = filled[train].mean(axis=0), filled[train].std(axis=0)
    sd[sd == 0] = 1
    state = {'low': low.tolist(), 'high': high.tolist(), 'median': median.tolist(),
             'mean': mean.tolist(), 'sd': sd.tolist()}
    return (filled-mean)/sd, state


def financial_graph(x, years, complete, k):
    """No labels, issuer identity, industry, or other relations enter this function."""
    edges = []
    for year in sorted(set(years)):
        ids = np.flatnonzero((years == year) & complete)
        count = min(k, len(ids)-1)
        if count <= 0:
            continue
        distances = euclidean_distances(x[ids], squared=True)
        np.fill_diagonal(distances, np.inf)
        neighbors = np.argsort(distances, axis=1, kind='stable')[:, :count]
        # Column = (neighbor source, receiving company).
        edges.append(np.vstack([ids[neighbors.reshape(-1)], np.repeat(ids, count)]))
    return np.concatenate(edges, axis=1) if edges else np.empty((2, 0), dtype=np.int64)


def permuted_graph(edges, years, complete, seed):
    n = len(years)
    indegree = np.bincount(edges[1], minlength=n)
    outdegree = np.bincount(edges[0], minlength=n)
    strata = defaultdict(list)
    for i in np.flatnonzero(complete):
        strata[int(years[i]), int(indegree[i]), int(outdegree[i])].append(i)
    rng, permutation = np.random.default_rng(seed), np.arange(n)
    for ids in strata.values():
        if len(ids) > 1:
            order = rng.permutation(ids)
            permutation[order] = np.roll(order, 1)
    changed = permutation[edges]
    for axis in (0, 1):
        assert np.array_equal(np.bincount(changed[axis], minlength=n), np.bincount(edges[axis], minlength=n))
    return changed


def neighbor_mean(x, edges):
    """Only one raw-feature hop; isolated nodes use their own features."""
    count = np.bincount(edges[1], minlength=len(x))
    total = np.zeros_like(x)
    np.add.at(total, edges[1], x[edges[0]])
    output = x.copy()
    active = count > 0
    output[active] = total[active] / count[active, None]
    return output


class OneLayer(nn.Module):
    def __init__(self, features, hidden):
        super().__init__()
        self.self_linear = nn.Linear(features, hidden)
        self.neighbor_linear = nn.Linear(features, hidden, bias=False)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x, neighbors):
        hidden = torch.relu(self.self_linear(x) + self.neighbor_linear(neighbors))
        return self.output(hidden).squeeze(1)


def train_neural(x, neighbors, y, masks, config, seed):
    torch.manual_seed(seed)
    net = OneLayer(x.shape[1], config['hidden_dim'])
    xt, nt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(neighbors, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    tr, va = masks['train'], masks['validation']
    ratio = (len(tr)-y[tr].sum()) / y[tr].sum()
    lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(ratio)))
    optimizer = torch.optim.Adam(net.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    best, best_epoch, best_state, history = -1., 0, None, []
    for epoch in range(1, config['max_epochs']+1):
        net.train()
        optimizer.zero_grad()
        loss = lossfn(net(xt, nt)[tr], yt[tr])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        if epoch % config['evaluate_every'] == 0:
            net.eval()
            with torch.no_grad():
                pred = torch.sigmoid(net(xt, nt)).double().numpy()
            ap = average_precision_score(y[va], pred[va])
            if ap > best + 1e-12:
                best, best_epoch, best_state = float(ap), epoch, copy.deepcopy(net.state_dict())
            history.append({'epoch': epoch, 'loss': loss.item(), 'validation_AP': float(ap), 'best_epoch': best_epoch})
            if epoch-best_epoch >= config['patience_epochs']:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        prediction = torch.sigmoid(net(xt, nt)).double().numpy()
    return net, prediction, history, {'best_epoch': best_epoch, 'last_epoch': epoch, 'validation_AP': best,
                                      'neural_parameters': sum(p.numel() for p in net.parameters()), 'positive_loss_weight': float(ratio)}


def thresholds(y, p):
    order = np.argsort(-p, kind='stable')
    ends = np.r_[np.flatnonzero(p[order][:-1] != p[order][1:]), len(p)-1]
    f1 = 2*np.cumsum(y[order])[ends] / (ends+1+y.sum())
    maxf1 = float(p[order][ends[np.argmax(f1)]])
    negatives = np.sort(p[y == 0])[::-1]
    cap = int(np.floor(.01*len(negatives)))
    return {'validation_max_F1': maxf1, 'validation_FPR_at_most_1pct': float(np.nextafter(negatives[cap], np.inf))}


def evaluate(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall = tp/max(tp+fp, 1), tp/(tp+fn)
    specificity = tn/(tn+fp)
    pr, re, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    out = {'N': len(y), 'positive': int(y.sum()), 'prevalence': float(y.mean()),
           'ROC_AUC': float(roc_auc_score(y, p)), 'AP': float(average_precision_score(y, p)),
           'PR_AUC_trapezoid': float(auc(re, pr)), 'KS': float((tpr-fpr).max()), 'threshold': threshold,
           'Precision': precision, 'Recall': recall, 'F1': 2*tp/max(2*tp+fp+fn, 1),
           'Accuracy': (tp+tn)/len(y), 'BalancedAccuracy': (recall+specificity)/2,
           'Specificity': specificity, 'MCC': float(matthews_corrcoef(y, pred)),
           'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}
    order = np.argsort(-p, kind='stable')
    # Fractional budget and score ties are allocated proportionally.
    for pct in (1, 5, 10):
        budget = len(y)*pct/100
        left, found = budget, 0.
        start = 0
        while start < len(y) and left > 1e-12:
            end = start+1
            while end < len(y) and p[order[end]] == p[order[start]]:
                end += 1
            take = min(left, end-start)
            found += take/(end-start)*y[order[start:end]].sum()
            left -= take
            start = end
        out.update({f'P_top{pct}': found/budget, f'R_top{pct}': found/y.sum(), f'found_top{pct}': found})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/financial_knn_v1.json')
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    source_before = sha256(args.input)
    assert config['neural_loss'] == 'balanced_BCE'
    assert config['distance'] == 'euclidean' and config['graph_complete_financials_only']
    run = args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'runs'), 'Row-level outputs must stay in the ignored runs directory'
    run.mkdir(parents=True, exist_ok=False)
    rows, raw, y, years, masks = load_data(args.input, config)
    x, preprocessing = preprocess(raw, masks['train'], config['winsor_quantiles'])
    complete = np.isfinite(raw).all(axis=1)
    edges = financial_graph(x, years, complete, config['k_neighbors'])
    shuffled = permuted_graph(edges, years, complete, config['permutation_seed'])
    assert (years[edges[0]] == years[edges[1]]).all()
    assert (edges[0] != edges[1]).all()
    assert (complete[edges[0]] & complete[edges[1]]).all()
    assert (years[shuffled[0]] == years[shuffled[1]]).all()
    neighbor = {'MLP': x, 'FinancialGraphSAGE': neighbor_mean(x, edges),
                'PermutedGraphSAGE': neighbor_mean(x, shuffled)}
    np.savez_compressed(run/'prepared_local.npz', x=x, y=y, years=years, complete=complete, edges=edges,
                        permuted_edges=shuffled, **{f'{part}_ids': ids for part, ids in masks.items()})
    write_csv(run/'node_index_local.csv', [{k:r[k] for k in ['company_code','prediction_date','label']} for r in rows])
    score_rows, metric_rows, seed_rows, setting_rows, curve_rows = [], [], [], [], []
    predictions = {}
    for model_name in config['models']:
        bag, seed_ap, seed_auc = [], [], []
        for seed in config['seeds']:
            if model_name == 'RandomForest':
                model = RandomForestClassifier(**config['rf'], n_jobs=2, random_state=seed)
                model.fit(x[masks['train']], y[masks['train']])
                p = model.predict_proba(x)[:, 1]
                joblib.dump({'model':model,'preprocessing':preprocessing,'features':config['features']}, run/f'{model_name}_{seed}.joblib', compress=3)
                info, history = {'best_epoch':'','last_epoch':'','validation_AP':float(average_precision_score(y[masks['validation']], p[masks['validation']]))}, []
            else:
                model, p, history, info = train_neural(x, neighbor[model_name], y, masks, config, seed)
                torch.save({'state':model.state_dict(),'preprocessing':preprocessing,'features':config['features'],
                            'hidden':config['hidden_dim'],'info':info}, run/f'{model_name}_{seed}.pt')
            assert np.isfinite(p).all()
            bag.append(p)
            setting_rows.append({'model':model_name,'seed':seed,**info})
            curve_rows.extend({'model':model_name,'seed':seed,**r} for r in history)
            threshold = thresholds(y[masks['validation']], p[masks['validation']])['validation_max_F1']
            for part in ['validation','test']:
                ids = masks[part]
                result = evaluate(y[ids],p[ids],threshold)
                seed_rows.append({'model':model_name,'seed':seed,'part':part,**result})
                if part=='test':
                    seed_ap.append(result['AP'])
                    seed_auc.append(result['ROC_AUC'])
            print(f'{model_name} seed={seed} validation_AP={info["validation_AP"]:.6f} epoch={info["best_epoch"]}',flush=True)
        prediction = np.mean(bag,axis=0)
        predictions[model_name]=prediction
        for rule,threshold in thresholds(y[masks['validation']],prediction[masks['validation']]).items():
            for part in ['validation','test']:
                ids=masks[part]
                metric_rows.append({'model':model_name,'part':part,'threshold_rule':rule,
                                    'test_seed_AP_SD':float(np.std(seed_ap,ddof=1)), 'test_seed_AUC_SD':float(np.std(seed_auc,ddof=1)),
                                    **evaluate(y[ids],prediction[ids],threshold)})
        for part in ['validation','test']:
            for i in masks[part]:
                score_rows.append({'model':model_name,'part':part,'company_code':rows[i]['company_code'],
                                   'prediction_date':rows[i]['prediction_date'],'label':int(y[i]),'score':float(prediction[i])})
    validation_aps={name:float(average_precision_score(y[masks['validation']], p[masks['validation']])) for name,p in predictions.items() if name!='PermutedGraphSAGE'}
    selected=max(validation_aps,key=validation_aps.get)
    write_csv(run/'metrics.csv',metric_rows)
    write_csv(run/'seed_metrics.csv',seed_rows)
    write_csv(run/'training_state.csv',setting_rows)
    write_csv(run/'curves.csv',curve_rows)
    write_csv(run/'predictions_local.csv',score_rows)
    coverage=[]
    degree=np.bincount(edges[1],minlength=len(x))
    for part,ids in masks.items():
        coverage.append({'part':part,'N':len(ids),'positive':int(y[ids].sum()),'graph_N':int((degree[ids]>0).sum()),
                         'graph_positive':int(y[ids[degree[ids]>0]].sum()),'incomplete_financial_N':int((~complete[ids]).sum()),
                         'edges':int(degree[ids].sum())})
    write_csv(run/'graph_summary.csv',coverage)
    manifest={'experiment_id':config['experiment_id'],'config':config,'preprocessing':preprocessing,
              'input_SHA256':source_before,'config_SHA256':sha256(args.config),'code_SHA256':sha256(__file__),
              'git_commit_before_training':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'versions':{p:importlib.metadata.version(p) for p in ['numpy','scikit-learn','torch','joblib']},
              'python':sys.version.split()[0],'fit_count':len(setting_rows),'selected_model':selected,
              'validation_APs':validation_aps,'graph_edges':int(edges.shape[1]),
              'permuted_edge_changed_fraction':float(np.any(edges!=shuffled,axis=0).mean()),
              'per_node_in_out_degree_preserved':True,'seconds':time.time()-started,
              'source_unchanged':sha256(args.input)==source_before}
    assert manifest['source_unchanged']
    (run/'manifest_local.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'done':True,'selected':selected,'validation_APs':validation_aps,'seconds':manifest['seconds']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
