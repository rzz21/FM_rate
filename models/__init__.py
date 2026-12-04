from utils import MODEL_ROOT
from pathlib import Path
from utils import ROOT
from .common import UnsupportedConfiguration
DEFAULTS={'lwm':'LWM/model_weights.pth','lwm11':'LWM1.1/models/model.pth','lwma':'LWMa/best_model.pth','swit':'SWiT/model_los_ula_10800.pth','csi_mae':'CSI-MAE/csi-mae-base.pth','csi_clip':'CSI-CLIP/model.pth'}
def checkpoint_path(name,size='tiny',path=None):
    return Path(path).resolve() if path else MODEL_ROOT/(f'WiFo/wifo_{size}.pkl' if name=='wifo' else DEFAULTS[name])
def build_model(name,**kwargs):
    kwargs['checkpoint']=checkpoint_path(name,kwargs.get('model_size','tiny'),kwargs.get('checkpoint'))
    if name in ('lwm','lwm11'):
        from .lwm import LWM
        return LWM(version=name,**kwargs)
    if name=='lwma':
        from .lwma import LWMa
        return LWMa(**kwargs)
    if name=='wifo':
        from .wifo import WiFo
        return WiFo(**kwargs)
    if name=='swit':
        from .swit import SWiT
        return SWiT(**kwargs)
    if name=='csi_mae':
        from .csi_mae import CSIMAE
        return CSIMAE(**kwargs)
    if name=='csi_clip':
        from .csi_clip import CSICLIP
        return CSICLIP(**kwargs)
    raise UnsupportedConfiguration(name)
