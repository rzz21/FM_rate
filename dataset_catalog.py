"""Shared scene names and task profiles for scan entry points."""
DATASETS={'rome':('deepmimo','city_22_rome_3p5'),'cairo':('deepmimo','city_24_cairo_3p5'),
          'munich':('sionna','munich'),'indoor':('sionna','office_corridor'),
          'quadrigaumi':('quadriga','UMi'),'quadrigauma':('quadriga','UMa')}
ALIASES={'office_corridor':'indoor','umi':'quadrigaumi','uma':'quadrigauma',
         'quadriga_umi':'quadrigaumi','quadriga_uma':'quadrigauma'}
OLD_TASKS='beam,los,delay'
NEW_TASKS='dominant_direction,angular_spread,dominant_delay'

def select_datasets(value):
    names=[ALIASES.get(n.strip().lower(),n.strip().lower()) for n in value.split(',')]
    if len(names)!=len(set(names)) or any(n not in DATASETS for n in names):
        raise ValueError('Select unique datasets from '+','.join(DATASETS))
    return names

def scene_tasks(name,profile,tasks):
    if profile=='uniform':return tasks
    if name in ('rome','cairo','munich'):return NEW_TASKS
    if name=='indoor':return OLD_TASKS+','+NEW_TASKS
    return OLD_TASKS
