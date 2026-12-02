"""Small integration runs: every stage, all three probes, actual checkpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from downstream import main
from utils import ROOT
for model,n,k,scene in [('lwm',32,32,'rome'),('lwm11',32,64,'cairo'),('lwma',32,128,'rome'),('swit',64,64,'rome'),('wifo',32,32,'munich')]:
    main(['--dataset-manifest',str(ROOT/f'data/pilot_{scene}/manifest.json'),'--model',model,'--n-ant',str(n),'--n-sc',str(k),'--stages','preprocessed,embedding,block_input,layers','--layers','last','--input-types','channel_all,cls,summary,mean_pool','--epochs','2','--device','cuda:0','--output-dir',str(ROOT/'outputs/pilot'),'--resume'])
