"""Export an explicit allowlist of aggregate artifacts; never export local rows/models."""
import argparse
import csv
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
AGGREGATES=('metrics.csv','seed_metrics.csv','training_state.csv','curves.csv','graph_summary.csv')
FORBIDDEN={'company_code','CompanyCode','发行人名称','issuer','prediction_date','score','label'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    manifest=json.loads((run/'manifest_local.json').read_text(encoding='utf-8'))
    destination=ROOT/'results'/manifest['experiment_id']
    destination.mkdir(parents=True,exist_ok=False)
    for name in AGGREGATES:
        with (run/name).open(encoding='utf-8-sig',newline='') as handle:
            reader=csv.DictReader(handle)
            assert not (set(reader.fieldnames)&FORBIDDEN),(name,reader.fieldnames)
        shutil.copyfile(run/name,destination/name)
    public={key:manifest[key] for key in ['experiment_id','config','config_SHA256','code_SHA256',
             'git_commit_before_training','versions','python','fit_count','selected_model','validation_APs',
             'graph_edges','permuted_edge_changed_fraction','per_node_in_out_degree_preserved','seconds','source_unchanged']}
    public['raw_data_included']=False
    public['row_level_predictions_included']=False
    public['models_included']=False
    (destination/'run_summary.json').write_text(json.dumps(public,ensure_ascii=False,indent=2),encoding='utf-8')
    print(destination)


if __name__=='__main__':
    main()
