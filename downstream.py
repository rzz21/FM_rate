from utils import SCENARIO_ROOT,SIONNA_PYTHON
"""Frozen wireless FM probes: train/test, saved-head evaluation, feature export."""
import argparse,json,logging,time,resource
from pathlib import Path
import numpy as np
import torch
from models import UnsupportedConfiguration
from probes import run_probe,UnsupportedIntervention
from tasks import labels,TASKS
from features import FeatureProvider,add_feature_arguments,stage_specs,prepare_dataset,prepare_model,feature_identity
from utils import parse_configured,ROOT,digest,sha256,write_json,write_csv,seed_all

def parser():
    p=add_feature_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--tasks',default='beam,los,delay');p.add_argument('--n-beams',type=int,default=64);p.add_argument('--beam-target',choices=['gain','se'],default='gain');p.add_argument('--metric-snr-db',type=float,default=10)
    p.add_argument('--probe-feature-transform',choices=['raw','centered','standardized','pca_remove','random_remove'],default='standardized',help='Probe input transform; statistics fit only on the selected probe training subset')
    p.add_argument('--data-seed',type=int,default=None,help='Defaults to legacy --seed')
    p.add_argument('--init-seed',type=int,default=42)
    p.add_argument('--pca-components',type=int,default=1)
    p.add_argument('--train-budgets',help='Comma-separated counts; 0 or all uses full training pool')
    p.add_argument('--scan-round',choices=['single','all_layers','last_post','both'],default='single')
    p.add_argument('--last-transforms',default='centered,standardized,pca_remove,random_remove')
    p.add_argument('--pca-ranks',default='1,4,16')
    p.add_argument('--head-type',choices=['linear','mlp'],default='linear');p.add_argument('--head-hidden-dim',type=int,default=128);p.add_argument('--head-dropout',type=float,default=.1)
    p.add_argument('--head-batch-size',type=int,default=256);p.add_argument('--epochs',type=int,default=100);p.add_argument('--lr',type=float,default=.001);p.add_argument('--weight-decay',type=float,default=.0001);p.add_argument('--patience',type=int,default=10);p.add_argument('--train-samples',type=int,default=0,help='0 uses all training samples; positive N selects N without replacement using --seed, leaving validation/test unchanged')
    p.add_argument('--save-downstream-head',action='store_true');p.add_argument('--load-downstream-head');p.add_argument('--eval-loaded-head-only',action='store_true')
    p.add_argument('--compatible-resume',action='store_true',help='Reuse audited complete configurations across scheduling changes')
    p.add_argument('--mode',choices=['train','eval','extract'],default='train')
    return p

def aggregate(root,plots=True):
    runs=[];probe=[]
    from resume import aggregate_configs
    files,chosen=aggregate_configs(root)
    for f in files:
        cfg=json.loads(f.read_text());run=f.parent;status=run/'status.json'
        runs.append(dict(run=str(run.relative_to(root)),**(json.loads(status.read_text()) if status.exists() else {'status':'running'})))
        if f not in chosen:continue
        for m in run.glob('probes/**/metrics.json'):
            obj=json.loads(m.read_text())
            for split in ('train','val','test'):
                probe.append(dict(run=str(run.relative_to(root)),stage=obj['stage'],readout=obj['readout'],task=obj['task'],split=split,train_samples=obj['train_samples'],head=cfg['head_type'],probe_feature_transform=obj.get('probe_feature_transform','standardized'),pca_components=obj.get('pca_components',0),data_seed=cfg.get('data_seed',cfg.get('seed')),init_seed=cfg.get('init_seed',42),**obj[split]))
    write_csv(root/'runs.csv',runs);write_csv(root/'probe_metrics.csv',probe)
    if probe and plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from collections import defaultdict
        (root/'figures').mkdir(exist_ok=True)
        for task,metric in [('beam','normalized_gain'),('los','balanced_accuracy'),('delay','mae_ns'),('dominant_direction','mae_u'),('angular_spread','mae_u'),('dominant_delay','mae_ns')]:
            groups=defaultdict(lambda:defaultdict(list))
            for row in probe:
                if row['task']!=task or row['split']!='test' or not row['stage'].startswith('layer_'):continue
                key='/'.join(row['run'].split('/')[1:-1])+':'+row['readout']+':'+row['head']+':n'+str(row['train_samples'])+':'+row['probe_feature_transform']+':k'+str(row['pca_components'])
                value=row.get(metric)
                if value is not None:groups[key][int(row['stage'].split('_')[1])].append(float(value))
            if not groups:continue
            fig,ax=plt.subplots(figsize=(9,4))
            for name,points in groups.items():
                xs=sorted(points);ys=[np.mean(points[x]) for x in xs]
                ax.plot(xs,ys,marker='.',label=name)
            ax.set(xlabel='Encoder layer',ylabel=metric,title=task)
            if len(groups)<=12:ax.legend(fontsize=6)
            fig.tight_layout();fig.savefig(root/'figures'/f'{task}_layers.png',dpi=120);plt.close(fig)


def main(argv=None,dataset=None,fixed_split=None,defer_aggregate=False):
    a=parse_configured(parser(),argv,source=False)
    a.data_seed=a.seed if a.data_seed is None else a.data_seed;a.seed=a.data_seed
    torch.set_num_threads(a.threads);seed_all(a.init_seed)
    if a.train_samples<0:raise ValueError('train-samples must be nonnegative')
    if min(a.batch_size,a.head_batch_size,a.epochs,a.patience)<=0:raise ValueError('Positive sizes required')
    if a.mode=='extract' and a.feature_cache!='disk':raise ValueError('extract mode requires explicit --feature-cache disk')
    if a.feature_cache=='disk' and not a.cache_dir:raise ValueError('--cache-dir required for explicit disk cache')
    if (a.mode=='eval' or a.eval_loaded_head_only) and not a.load_downstream_head:raise ValueError('Evaluation requires --load-downstream-head')
    ds,split,cfg=prepare_dataset(a,dataset)
    if fixed_split is not None:split=fixed_split;cfg['evaluation_subset_hash']=digest({k:list(map(int,v)) for k,v in split.items()})
    budgets=parse_budgets(a.train_budgets) if a.train_budgets else [a.train_samples]
    if any(n>len(split['train']) for n in budgets):raise ValueError('Training budget exceeds spatial training pool')
    run_hash=digest({k:v for k,v in cfg.items() if k not in ('resume','output_dir')})
    name=a.model+('-'+a.model_size if a.model=='wifo' else '')+('-random' if a.random_init else '')
    if a.checkpoint:name+='-'+Path(a.checkpoint).stem
    root=Path(a.output_dir);out=root/'runs'/ds.meta['dataset_id']/name/f'{a.preprocess}_N{a.n_ant}_K{a.n_sc}'/f'data{a.data_seed}_init{a.init_seed}_{run_hash}'
    if a.compatible_resume:
        from resume import completed_match
        prior=completed_match(out.parent,cfg)
        if prior is not None:
            print(f'Skip completed scene/config: {prior}',flush=True)
            return str(prior)
    if out.exists():
        if not a.resume:raise FileExistsError(f'{out}: use --resume')
        # A killed/interrupted process may have created the directory before
        # writing status.json. --resume must also accept this incomplete state.
        if (out/'status.json').exists():
            status=json.loads((out/'status.json').read_text())
            if status['status'] in ('complete','skipped'):print(out);return str(out)
    out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',cfg)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(out/'run.log'),logging.StreamHandler()],force=True)
    start=time.time()
    if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    try:
        model=prepare_model(a,ds,split)
        specs=stage_specs(model,a)
        if not specs:raise ValueError('No available stage/readout combinations')
        if a.load_downstream_head and (len(specs)!=1 or len(a.tasks.split(','))!=1 or len(budgets)!=1 or a.scan_round!='single'):raise ValueError('Loading a head requires exactly one stage/readout/task')
        if a.mode in ('train','eval'):
            targets=labels(ds,np.arange(ds.size),a.n_beams,a.beam_target,a.metric_snr_db,tasks=a.tasks)
        feature_info=[]
        feature_key=digest(feature_identity(cfg))
        from layer_cache import providers,budget_groups
        groups=budget_groups(ds,model,specs,a,split,budgets)
        order=np.random.default_rng(a.data_seed).permutation(split['train'])
        for group_budgets in groups:
            max_n=len(order) if 0 in group_budgets else max(group_budgets)
            ids=np.concatenate((order[:max_n],split['val'],split['test']))
            priority=np.concatenate((split['val'],split['test'],order[:max_n]))
            if a.feature_cache=='ram':
                iterator=providers(ds,model,specs,a,ids,priority)
            else:
                def original_providers():
                    for stage,readout in specs:
                        provider=FeatureProvider(ds,model,stage,readout,a)
                        provider.prepare(Path(a.cache_dir)/feature_key if a.cache_dir else out/'unused_cache')
                        yield stage,readout,provider
                iterator=original_providers()
            for stage,readout,provider in iterator:
                treatments=stage_treatments(a,stage,model)
                if not treatments:continue
                feature_info.append(dict(stage=stage,readout=readout,dimension=provider.dim,cache_bytes=provider.bytes,full_features=readout in ('flat','all','channel_all'),norm_boundary='post block; WiFo/CSI-MAE terminal layer includes final LayerNorm'))
                write_json(out/'features.json',feature_info)
                if a.mode in ('train','eval'):
                    import copy
                    for round_name,transform,k in treatments:
                        for budget in group_budgets:
                            probe_args=copy.copy(a);probe_args.train_samples=budget;probe_args.probe_feature_transform=transform;probe_args.pca_components=k
                            transform_name=transform+(f'_k{k}' if transform.endswith('_remove') else '')
                            for task in a.tasks.split(','):
                                if task not in TASKS:raise ValueError(task)
                                probe_out=out/'probes'/f'{stage}_{readout}'/task/f'n{budget or len(split["train"])}'/a.head_type/round_name/transform_name
                                identity=dict(feature_identity(cfg),evaluation_subset_hash=cfg.get('evaluation_subset_hash'),stage=stage,readout=readout,task=task,
                                    data_seed=a.data_seed,init_seed=a.init_seed,train_samples=budget,transform=transform,pca_components=k,
                                    head_type=a.head_type,hidden=a.head_hidden_dim,dropout=a.head_dropout,n_beams=a.n_beams,beam_target=a.beam_target,
                                    metric_snr_db=a.metric_snr_db,lr=a.lr,weight_decay=a.weight_decay,epochs=a.epochs,patience=a.patience,head_batch_size=a.head_batch_size)
                                if a.resume and (probe_out/'metrics.json').exists():continue
                                if a.resume and (probe_out/'skipped.json').exists():continue
                                try:
                                    r=run_probe(provider,split,targets,task,probe_args,probe_out,identity)
                                    logging.info('%s/%s %s n=%s %s test=%s',stage,readout,task,budget,transform_name,r['test'])
                                except UnsupportedIntervention as exc:
                                    write_json(probe_out/'skipped.json',dict(reason=str(exc),identity=identity));logging.info('Skipping intervention: %s',exc)
                                provider.probe_transform_cache=getattr(provider,'probe_transform_cache',None)
                del provider
        write_json(out/'status.json',{'status':'complete'})
    except UnsupportedConfiguration as e:
        logging.info('Unsupported configuration: %s',e);write_json(out/'status.json',dict(status='skipped',reason=str(e)))
    except Exception as e:
        logging.exception('Run failed');write_json(out/'status.json',dict(status='failed',reason=str(e)));raise
    finally:
        logging.info('elapsed_s=%.3f peak_cpu_rss_MiB=%.1f peak_cuda_allocated_MiB=%.1f',time.time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else 0)
        if not defer_aggregate:aggregate(root)
    print(out)
    return str(out)


def parse_budgets(value):
    values=[0 if x.strip()=='all' else int(x) for x in value.split(',')]
    if not values or any(x<0 for x in values):raise ValueError('Budgets must be nonnegative; all/0 uses full pool')
    return list(dict.fromkeys(values))


def stage_treatments(a,stage,model):
    if a.scan_round=='single':return [('single',a.probe_feature_transform,a.pca_components if a.probe_feature_transform.endswith('_remove') else 0)]
    result=[]
    if a.scan_round in ('all_layers','both'):result.append(('all_layers','raw',0))
    if a.scan_round in ('last_post','both') and model is not None and stage==f'layer_{model.depth:02d}':
        for mode in dict.fromkeys(a.last_transforms.split(',')):
            if mode not in ('centered','standardized','pca_remove','random_remove'):raise ValueError('Last transforms exclude raw, already run in all_layers')
            for k in (list(dict.fromkeys(map(int,a.pca_ranks.split(',')))) if mode.endswith('_remove') else [0]):
                if mode.endswith('_remove') and k<1:raise ValueError('Removal rank must be positive')
                result.append(('last_post',mode,k))
    return result


def evaluation_split(dataset,data_seed=42,eval_samples=2000):
    original=dataset.split()
    if any(len(original[k])<eval_samples for k in ('val','test')):raise ValueError('Not enough held-out samples for requested fixed evaluation size')
    result={'train':np.asarray(original['train'],dtype=int)}
    for name in ('val','test'):
        result[name]=np.random.default_rng(data_seed).permutation(original[name])[:eval_samples]
    # Same permutation as representation analysis with analysis_seed=data_seed.
    return result


def scan_main(argv=None):
    import gc,sys,copy
    from memory_data import build_memory_dataset
    from scan_plan import downstream_jobs,shard_jobs
    from dataset_catalog import DATASETS,select_datasets,scene_tasks
    p=argparse.ArgumentParser(description='RAM downstream sweep: raw all stages + final-layer postprocessing')
    p.add_argument('--scan-memory',action='store_true')
    p.add_argument('--datasets',default='rome,cairo,munich');p.add_argument('--models',default='raw,lwm,lwm11,lwma,wifo,swit,csi_mae,csi_clip')
    p.add_argument('--lwma-preprocess',choices=['native','aligned','both'],default='native')
    p.add_argument('--job-shard',default='0/1',help='Zero-based INDEX/COUNT; balanced disjoint model/config subsets')
    p.add_argument('--task-profile',choices=['uniform','extension'],default='uniform',help='extension: old cities=new probes, indoor=all six, QuaDRiGa=original three')
    p.add_argument('--wifo-sizes',default='tiny,little,small,base')
    p.add_argument('--exclude-jobs',default='',help='Comma-separated model:size:NxK exclusions, e.g. wifo:base:64x128')
    p.add_argument('--grids',default='32x32,32x64,32x128,64x32,64x64,64x128')
    p.add_argument('--swit-checkpoints',default='model_los_ula_10800.pth')
    p.add_argument('--feature-strategy',choices=['auto','all','layerwise','partial','legacy'],default='auto')
    p.add_argument('--host-reserve-gb',type=float,default=8)
    p.add_argument('--no-compatible-resume',action='store_true')
    p.add_argument('--aggregate-only',action='store_true')
    p.add_argument('--data-seed',type=int,default=42);p.add_argument('--init-seed',type=int,default=42)
    p.add_argument('--train-budgets',default='128,512,2048,8192')
    p.add_argument('--scan-round',choices=['all_layers','last_post','both'],default='both')
    p.add_argument('--last-transforms',default='centered,standardized,pca_remove,random_remove');p.add_argument('--pca-ranks',default='1,4,16')
    p.add_argument('--noise-snr-db',default='none');p.add_argument('--sample-num',type=int,default=30000);p.add_argument('--eval-samples',type=int,default=2000)
    p.add_argument('--scenario-root',default=str(SCENARIO_ROOT));p.add_argument('--sionna-python',default=SIONNA_PYTHON);p.add_argument('--sionna-rays',type=int,default=1000000)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=4);p.add_argument('--head-batch-size',type=int,default=256);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-cache-gb',type=float,default=32);p.add_argument('--epochs',type=int,default=100);p.add_argument('--patience',type=int,default=10)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--weight-decay',type=float,default=.0001)
    p.add_argument('--tasks',default='beam,los,delay');p.add_argument('--save-downstream-head',action='store_true')
    p.add_argument('--output-dir',default=str(ROOT/'outputs/downstream_scan_clean'));p.add_argument('--plan-only',action='store_true')
    a=p.parse_args(argv);budgets=parse_budgets(a.train_budgets)
    if min(a.eval_samples,a.sample_num,a.max_cache_gb,a.epochs,a.patience,a.batch_size,a.head_batch_size)<=0:raise ValueError('Sizes and budgets must be positive')
    stage_treatments(a,'layer_01',argparse.Namespace(depth=1))
    names=DATASETS
    selected=select_datasets(a.datasets);models=a.models.split(',')
    if any(t not in TASKS for t in a.tasks.split(',')):raise ValueError('Unknown task')
    jobs=[j for j in downstream_jobs(a.models,a.wifo_sizes,a.grids,a.swit_checkpoints,a.lwma_preprocess) if not (a.scan_round=='last_post' and j['model']=='raw')]
    excluded=set(filter(None,a.exclude_jobs.split(',')))
    valid_exclusions={f'{j["model"]}:{j["model_size"]}:{j["n_ant"]}x{j["n_sc"]}' for j in jobs}
    if excluded-valid_exclusions:raise ValueError(f'Exclusions not in selected plan: {excluded-valid_exclusions}')
    jobs=[j for j in jobs if f'{j["model"]}:{j["model_size"]}:{j["n_ant"]}x{j["n_sc"]}' not in excluded]
    jobs,shard_loads=shard_jobs(jobs,a.job_shard)
    if a.aggregate_only:
        from resume import job_lock
        with job_lock(a.output_dir,'aggregate',blocking=True):aggregate(Path(a.output_dir),plots=False)
        return
    if a.plan_only:
        print(json.dumps(dict(vars(a),budgets=budgets,jobs_per_scene=len(jobs),jobs=jobs,shard_costs=shard_loads,scene_tasks={name:scene_tasks(name,a.task_profile,a.tasks) for name in selected}),indent=2));return
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA initialization failed; check nvidia-smi and driver before starting')
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    # Separate scan invocations retain metadata; never overwrite previous scene records.
    import os,uuid
    sid=digest(vars(a))+'_'+str(os.getpid())+'_'+uuid.uuid4().hex[:6];write_json(root/'scans'/f'{sid}.json',dict(vars(a),jobs=jobs))
    statuses=[]
    for name in selected:
        source,scenario=names[name]
        current_tasks=scene_tasks(name,a.task_profile,a.tasks)
        print(f'Preparing {name}; tasks={current_tasks}; memory sample target={a.sample_num} (QuaDRiGa uses stored drops)',flush=True)
        dataset=build_memory_dataset(source,scenario,a.sample_num,a.data_seed,a.scenario_root,sionna_python=a.sionna_python,samples_per_src=a.sionna_rays)
        split=evaluation_split(dataset,a.data_seed,a.eval_samples)
        if max(budgets)>len(split['train']):raise ValueError(f'{name}: requested budget exceeds {len(split["train"])} training samples')
        write_json(root/'splits'/f'{dataset.meta["dataset_id"]}_{a.data_seed}_{a.eval_samples}.json',dict(data_seed=a.data_seed,train_pool=len(split['train']),sample_ids={k:dataset.index['sample_id'][v].tolist() for k,v in split.items()}))
        for i,j in enumerate(jobs,1):
            print(f'{name} model/config {i}/{len(jobs)} {j}',flush=True)
            opts=['--dataset-manifest',str(dataset.path),'--model',j['model'],'--n-ant',str(j['n_ant']),'--n-sc',str(j['n_sc']),
                '--preprocess',j['preprocess'],'--input-types',j['readouts'],'--stages','raw' if j['model']=='raw' else ('layers' if a.scan_round=='last_post' else 'preprocessed,embedding,block_input,layers'),
                '--layers','last' if a.scan_round=='last_post' else 'all','--head-type','linear','--feature-cache','ram','--resume']
            for key in ('data_seed','init_seed','train_budgets','scan_round','last_transforms','pca_ranks','noise_snr_db','device','batch_size','head_batch_size','threads','max_cache_gb','feature_strategy','host_reserve_gb','epochs','patience','lr','weight_decay','tasks','output_dir'):
                opts+=['--'+key.replace('_','-'),str(current_tasks if key=='tasks' else getattr(a,key))]
            if j.get('checkpoint'):opts+=['--checkpoint',j['checkpoint']]
            if j.get('model_size'):opts+=['--model-size',j['model_size']]
            if a.save_downstream_head:opts+=['--save-downstream-head']
            if not a.no_compatible_resume:opts+=['--compatible-resume']
            start=time.time()
            try:
                from resume import job_lock
                with job_lock(root,dict(dataset_id=dataset.meta['dataset_id'],job=j,data_seed=a.data_seed,init_seed=a.init_seed)):
                    result=main(opts,dataset=dataset,fixed_split=split,defer_aggregate=True)
                statuses.append(dict(dataset=name,**j,status='complete',run=result,seconds=time.time()-start))
            except Exception as exc:
                statuses.append(dict(dataset=name,**j,status='failed',error=str(exc)));raise
            finally:write_csv(root/'scans'/f'{sid}_status.csv',statuses)
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        del dataset;gc.collect()
        from resume import job_lock
        with job_lock(root,'aggregate',blocking=True):aggregate(root,plots=False)
    print(root)

if __name__=='__main__':
    import sys
    if '--scan-memory' in sys.argv:scan_main()
    else:main()
