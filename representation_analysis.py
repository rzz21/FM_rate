from utils import MODEL_ROOT
from utils import SCENARIO_ROOT,SIONNA_PYTHON
"""Cosine/MCC (Demystifying convention), TwoNN and participation ratio.
Independent analysis entry point; no probe training and no D x D covariance.
"""
import argparse
from pathlib import Path
import numpy as np
from utils import write_csv

def cosine_mcc(x,pair_seed,center=None):
    # Work in feature chunks: never duplicate a multi-GB complete-token matrix.
    norms2=np.zeros(len(x),np.float64)
    for j in range(0,x.shape[1],2048):
        q=x[:,j:j+2048].astype(np.float64)
        if center is not None:q-=center[j:j+2048]
        norms2+=(q*q).sum(1)
    valid=np.flatnonzero(norms2>1e-40)
    if len(valid)<3:return {'valid_samples':len(valid),'cosine_mean':None,'mcc':None},None
    order=np.random.default_rng(pair_seed).permutation(valid)
    norms=np.sqrt(norms2[order]);avg=np.empty(x.shape[1],np.float64);cos=np.zeros(len(order)-1,np.float64)
    for j in range(0,x.shape[1],2048):
        q=x[order,j:j+2048].astype(np.float64)
        if center is not None:q-=center[j:j+2048]
        q/=norms[:,None];c=q[:-1]*q[1:];avg[j:j+2048]=c.mean(0);cos+=c.sum(1)
    top=np.argsort(avg)[-10:][::-1]
    result=dict(valid_samples=len(valid),pairs=len(cos),cosine_mean=float(cos.mean()),cosine_q05=float(np.quantile(cos,.05)),cosine_q50=float(np.median(cos)),cosine_q95=float(np.quantile(cos,.95)),mcc=float(avg.max()),mcc_dimension=int(avg.argmax()),top_dimensions=';'.join(map(str,top)),top_contributions=';'.join(map(str,avg[top])))
    return result,avg

def intrinsic(x,device='cpu'):
    # Accumulate a sample Gram in feature chunks, float64; no giant D x D matrix.
    n,d=x.shape
    if str(device).startswith('cuda'):
        import torch
        with torch.no_grad():
            accumulator=torch.zeros((n,n),dtype=torch.float64,device=device)
            for j in range(0,d,2048):
                q=torch.as_tensor(x[:,j:j+2048].copy(),device=device,dtype=torch.float64)
                accumulator.addmm_(q,q.T)
            gram=accumulator.cpu().numpy()
            del accumulator,q
    else:
        gram=np.zeros((n,n),np.float64)
        for j in range(0,d,2048):
            q=x[:,j:j+2048].astype(np.float64);gram+=q@q.T
    diag=np.diag(gram);distance2=np.maximum(diag[:,None]+diag[None,:]-2*gram,0)
    np.fill_diagonal(distance2,np.inf)
    nearest=np.partition(distance2,1,axis=1)[:,:2];nearest.sort(axis=1)
    valid=(nearest[:,0]>np.maximum(diag,1e-30)*1e-12)&np.isfinite(nearest[:,1])&(nearest[:,1]>nearest[:,0])
    logs=.5*np.log(nearest[valid,1]/nearest[valid,0])
    twonn=float(1/logs.mean()) if len(logs)>2 and logs.mean()>0 else None
    centered=gram-gram.mean(0)[None,:]-gram.mean(1)[:,None]+gram.mean()
    eigen=np.maximum(np.linalg.eigvalsh(centered),0)
    pr=float(eigen.sum()**2/(eigen@eigen)) if eigen@eigen>0 else None
    return dict(twonn=twonn,twonn_valid_samples=int(valid.sum()),duplicate_or_tied_fraction=float(1-valid.mean()),participation_ratio=pr),eigen[::-1]

def analyze(provider,ids,train_mean,out,seed=42,save_details=False,device='cpu'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    x=provider.get(ids);rows=[];details={}
    for mode,center in [('original',None),('centered',train_mean)]:
        row,contrib=cosine_mcc(x,seed,center);row.update(stage=provider.stage,readout=provider.readout,centering=mode,dimensions=x.shape[1],n=len(ids))
        if mode=='original':
            dimensions,eigen=intrinsic(x,device);row.update(dimensions);details['eigenvalues']=eigen
        rows.append(row)
        if contrib is not None:details['contribution_'+mode]=contrib
    if save_details:np.savez_compressed(out/f'{provider.stage}_{provider.readout}_details.npz',**details)
    # Store small figures, not raw sample-pair tensors.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for mode in ('original','centered'):
        if 'contribution_'+mode in details:
            v=np.sort(details['contribution_'+mode])[::-1][:50];axes[0].plot(v,label=mode)
    axes[0].set(title='Top dimension cosine contributions',xlabel='Rank');axes[0].legend()
    if 'eigenvalues' in details:axes[1].plot(details['eigenvalues'][:100]);axes[1].set(title='Centered Gram spectrum',xlabel='Rank')
    fig.tight_layout();(out/'figures').mkdir(exist_ok=True);fig.savefig(out/'figures'/f'{provider.stage}_{provider.readout}.png',dpi=120);plt.close(fig)
    return rows

def parser():
    from features import add_feature_arguments
    p=add_feature_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--analysis-samples',type=int,default=512)
    p.add_argument('--analysis-split',choices=['train','val','test'],default='train')
    p.add_argument('--exact-analysis-samples',action='store_true',help='Fail rather than reduce the requested sample count')
    p.add_argument('--analysis-seed',type=int,default=42)
    p.add_argument('--save-analysis-details',action='store_true')
    return p


def main(argv=None,dataset=None):
    import csv,json,logging,time,resource
    import torch
    from features import FeatureProvider,prepare_dataset,prepare_model,stage_specs,feature_identity,feature_statistics
    from models import UnsupportedConfiguration
    from utils import parse_configured,seed_all,digest,write_json

    args=parse_configured(parser(),argv)
    if min(args.batch_size,args.analysis_samples,args.max_cache_gb)<=0:
        raise ValueError('Positive batch, sample count and memory budget required')
    if args.feature_cache=='disk' and not args.cache_dir:
        raise ValueError('--cache-dir required for explicit disk cache')
    torch.set_num_threads(args.threads);seed_all(args.seed)
    dataset,split,config=prepare_dataset(args,dataset)
    identity=feature_identity(config)
    analysis_identity=dict(identity,dataset_id=dataset.meta['dataset_id'],checkpoint=args.checkpoint,analysis_seed=args.analysis_seed,
        analysis_samples=args.analysis_samples,analysis_split=args.analysis_split,exact_analysis_samples=args.exact_analysis_samples,max_cache_gb=args.max_cache_gb,
        save_analysis_details=args.save_analysis_details)
    root=Path(args.output_dir)
    out=root/'representations'/digest(analysis_identity)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'config.json',analysis_identity)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(out/'run.log'),logging.StreamHandler()],force=True)
    start=time.time();rows=[]
    if (out/'metrics.csv').exists():
        with (out/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    try:
        model=prepare_model(args,dataset,split)
        specs=stage_specs(model,args)
        if not specs:raise ValueError('No available stage/readout combinations')
        pool=split[args.analysis_split]
        if args.exact_analysis_samples and len(pool)<args.analysis_samples:
            raise ValueError(f'{args.analysis_split} has only {len(pool)} samples; exactly {args.analysis_samples} requested')
        subset_key=digest(dict(split=config['split_sha256'],partition=args.analysis_split,seed=args.analysis_seed,n=args.analysis_samples))
        subset_path=dataset.path.parent/f'analysis_subset_{subset_key}.npy'
        if not subset_path.exists():
            np.save(subset_path,np.random.default_rng(args.analysis_seed).permutation(pool)[:args.analysis_samples])
        subset=np.load(subset_path)
        for stage,readout in specs:
            if any(row['stage']==stage and row['readout']==readout for row in rows):
                logging.info('Reusing analysis %s/%s',stage,readout);continue
            provider=FeatureProvider(dataset,model,stage,readout,args)
            # Analysis needs only training features; no full-dataset RAM extraction.
            # An explicitly selected disk cache can be shared with downstream.
            if args.feature_cache=='disk':provider.prepare(Path(args.cache_dir)/digest(identity))
            cap=int(args.max_cache_gb*1024**3/max(8*provider.dim,1))
            if args.exact_analysis_samples and cap<len(subset):raise MemoryError('Insufficient RAM budget for exact analysis; increase --max-cache-gb, sample count will not be reduced')
            ids=subset[:min(len(subset),cap)]
            if len(ids)<4:raise MemoryError('Analysis budget too small for four samples')
            mean,_=feature_statistics(provider,split['train'],args.batch_size)
            new_rows=analyze(provider,ids,mean,out,args.analysis_seed,args.save_analysis_details,args.device)
            for row in new_rows:
                row['sample_subset']=str(subset_path);row['subset_prefix_n']=len(ids);row['analysis_split']=args.analysis_split
            rows.extend(new_rows);write_csv(out/'metrics.csv',rows)
            del provider
        write_json(out/'status.json',{'status':'complete'})
    except UnsupportedConfiguration as exc:
        logging.info('Unsupported configuration: %s',exc)
        write_json(out/'status.json',dict(status='skipped',reason=str(exc)))
    except Exception as exc:
        logging.exception('Analysis failed')
        write_json(out/'status.json',dict(status='failed',reason=str(exc)))
        raise
    finally:
        logging.info('elapsed_s=%.3f peak_cpu_rss_MiB=%.1f peak_cuda_allocated_MiB=%.1f',
            time.time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            torch.cuda.max_memory_allocated()/1024**2 if args.device.startswith('cuda') else 0)
        summary=[]
        for file in sorted((root/'representations').glob('*/metrics.csv')):
            info=json.loads((file.parent/'config.json').read_text())
            labels={k:info.get(k) for k in ('dataset_id','model','model_size','checkpoint','n_ant','n_sc','preprocess')}
            with file.open() as f:
                for row in csv.DictReader(f):summary.append(dict(analysis_id=file.parent.name,**labels,**row))
        write_csv(root/'representation_metrics.csv',summary)
    print(out)


def scan_jobs():
    """Every supported N/K view; all downloaded checkpoints, no mean/channel_all."""
    from utils import ROOT
    swit=sorted((MODEL_ROOT/'SWiT').glob('*.pth'))
    if len(swit)!=11:raise ValueError(f'Expected 11 SWiT checkpoints, found {len(swit)}')
    jobs=[]
    for n in (32,64):
        for k in (32,64,128):
            jobs.append(dict(model='raw',n_ant=n,n_sc=k,preprocess='native',readouts='all'))
            for model in ('lwm','lwm11','lwma','wifo','swit'):
                if model=='lwm' and (n,k)!=(32,32):continue
                if model=='swit' and n!=64:continue
                views=['native','aligned'] if model in ('lwma','swit') and k!=32 else ['native']
                checkpoints=swit if model=='swit' else [None]
                sizes=['tiny','little','small','base','large'] if model=='wifo' else ['tiny']
                for checkpoint in checkpoints:
                    for size in sizes:
                        for view in views:
                            jobs.append(dict(model=model,n_ant=n,n_sc=k,preprocess=view,model_size=size,checkpoint=str(checkpoint) if checkpoint else None,readouts='all,cls' if model in ('lwm','lwm11','lwma') else 'all'))
    return jobs


def scan_main(argv=None):
    """Single process per scan; each source is generated once in RAM then released."""
    import gc,json,sys,time
    import torch
    from memory_data import build_memory_dataset
    from utils import ROOT,write_json,write_csv
    p=argparse.ArgumentParser(description=scan_main.__doc__)
    p.add_argument('--scan-memory',action='store_true')
    p.add_argument('--datasets',default='rome,cairo,munich')
    p.add_argument('--scenario-root',default=str(SCENARIO_ROOT))
    p.add_argument('--sample-num',type=int,default=30000,help='Mother paths in RAM only')
    p.add_argument('--analysis-samples',type=int,default=2000)
    p.add_argument('--noise-snr-db',default='none',help='none disables observation noise')
    p.add_argument('--analysis-seed',type=int,default=42);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-cache-gb',type=float,default=32)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--sionna-python',default=SIONNA_PYTHON)
    p.add_argument('--sionna-rays',type=int,default=1000000)
    p.add_argument('--output-dir',default=str(ROOT/'outputs/representation_scan_clean'))
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args(argv)
    if a.device!='cuda:0':raise ValueError('This scan is configured for GPU0 only')
    names={'rome':('deepmimo','city_22_rome_3p5'),'cairo':('deepmimo','city_24_cairo_3p5'),'munich':('sionna','munich')}
    selected=a.datasets.split(',')
    if len(set(selected))!=len(selected) or any(x not in names for x in selected):raise ValueError('Use rome,cairo,munich once each; QuaDRiGa is excluded')
    jobs=scan_jobs()
    if a.plan_only:
        print(json.dumps(dict(datasets=selected,jobs_per_dataset=len(jobs),total_jobs=len(jobs)*len(selected),analysis_split='test',samples_per_job=a.analysis_samples,device=a.device,noise_snr_db=a.noise_snr_db,output_dir=a.output_dir,stages='raw/preprocessed/embedding/block_input/all layers',jobs=jobs),indent=2));return
    if not torch.cuda.is_available():raise RuntimeError('GPU0 access required')
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    write_json(root/'scan_config.json',dict(vars(a),jobs=jobs))
    statuses=[]
    for name in selected:
        source,scenario=names[name]
        print(f'Preparing {name}: {a.sample_num} paths in RAM only',flush=True)
        dataset=build_memory_dataset(source,scenario,a.sample_num,a.seed,a.scenario_root,sionna_python=a.sionna_python,samples_per_src=a.sionna_rays)
        n_test=len(dataset.split()['test'])
        if n_test<a.analysis_samples:raise ValueError(f'{name}: only {n_test} held-out samples; cannot use {a.analysis_samples}. No training samples will be substituted.')
        print(f'{name}: {n_test} test links; every job uses the same {a.analysis_samples}',flush=True)
        for i,job in enumerate(jobs,1):
            start=time.time()
            options=['--dataset-manifest',str(dataset.path),'--model',job['model'],'--n-ant',str(job['n_ant']),'--n-sc',str(job['n_sc']),
                '--preprocess',job['preprocess'],'--stages','raw' if job['model']=='raw' else 'preprocessed,embedding,block_input,layers',
                '--layers','all','--input-types',job['readouts'],'--analysis-split','test','--analysis-samples',str(a.analysis_samples),'--exact-analysis-samples',
                '--noise-snr-db',a.noise_snr_db,'--analysis-seed',str(a.analysis_seed),'--seed',str(a.seed),'--device',a.device,'--batch-size',str(a.batch_size),'--threads',str(a.threads),
                '--feature-cache','none','--max-cache-gb',str(a.max_cache_gb),'--output-dir',str(root),'--resume']
            if job.get('checkpoint'):options+=['--checkpoint',job['checkpoint']]
            if job.get('model_size'):options+=['--model-size',job['model_size']]
            print(f'{name} job {i}/{len(jobs)}: {job}',flush=True)
            try:
                main(options,dataset=dataset)
                statuses.append(dict(dataset=name,**job,status='complete',seconds=time.time()-start))
            except Exception as exc:
                statuses.append(dict(dataset=name,**job,status='failed',error=str(exc),seconds=time.time()-start))
                write_csv(root/'scan_status.csv',statuses);raise
            write_csv(root/'scan_status.csv',statuses)
            gc.collect();torch.cuda.empty_cache()
        del dataset;gc.collect();torch.cuda.empty_cache()
        print(f'{name}: RAM paths released',flush=True)


if __name__=='__main__':
    import sys
    if '--scan-memory' in sys.argv:scan_main()
    else:main()
