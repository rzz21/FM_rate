"""Create independent office assets under the external scene root, on demand."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

def _build_office_scene(folder):
    ROOT=Path(folder)
    ROOT.mkdir(parents=True,exist_ok=True)
    meshdir = ROOT / 'meshes'
    meshdir.mkdir(exist_ok=True)
    scene = ET.Element('scene', version='2.1.0')
    for material in ('concrete', 'plasterboard'):
        b = ET.SubElement(scene, 'bsdf', type='itu-radio-material', id=material)
        ET.SubElement(b, 'string', name='type', value=material)
        ET.SubElement(b, 'float', name='thickness', value='0.15')
    
    def box(name, lo, hi, material):
        x,y,z=lo; X,Y,Z=hi
        vertices=[(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
        faces=[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        content='ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\nelement face 12\nproperty list uchar int vertex_indices\nend_header\n'
        content+=''.join('%g %g %g\n'%v for v in vertices)
        content+=''.join('3 %d %d %d\n'%f for f in faces)
        (meshdir / (name+'.ply')).write_text(content)
        shape=ET.SubElement(scene,'shape',type='ply',id=name)
        ET.SubElement(shape,'string',name='filename',value='meshes/'+name+'.ply')
        ET.SubElement(shape,'boolean',name='face_normals',value='true')
        ET.SubElement(shape,'ref',id=material,name='bsdf')
    
    box('floor',(-.15,-.15,-.15),(40.15,20.15,0),'concrete')
    box('ceiling',(-.15,-.15,3),(40.15,20.15,3.15),'concrete')
    for name,lo,hi in [('west',(-.15,0,0),(0,20,3)),('east',(40,0,0),(40.15,20,3)),('south',(-.15,-.15,0),(40.15,0,3)),('north',(-.15,20,0),(40.15,20.15,3))]:
        box(name,lo,hi,'concrete')
    # Four rooms on either side of a four-metre-wide central corridor.
    # Door openings are 1.5 m wide and 2.2 m high; no opaque door leaf.
    regions=[dict(name='corridor',xy_min=[.4,8.4],xy_max=[39.6,11.6])]
    for side,y in [('south',8),('north',12)]:
        for i in range(4):
            start=i*10; door=start+4.25
            box(f'{side}_{i}_left',(start,y-.075,0),(door,y+.075,3),'plasterboard')
            box(f'{side}_{i}_right',(door+1.5,y-.075,0),(start+10,y+.075,3),'plasterboard')
            box(f'{side}_{i}_lintel',(door,y-.075,2.2),(door+1.5,y+.075,3),'plasterboard')
            regions.append(dict(name=f'{side}_room_{i+1}',xy_min=[start+.4,.4 if side=='south' else 12.4],xy_max=[start+9.6,7.6 if side=='south' else 19.6]))
        for i in range(1,4):
            box(f'{side}_partition_{i}',(i*10-.075,0 if side=='south' else 12.075,0),(i*10+.075,7.925 if side=='south' else 20,3),'plasterboard')
    ET.indent(scene)
    ET.ElementTree(scene).write(ROOT/'office_corridor.xml',encoding='utf-8',xml_declaration=True)
    config=dict(scene='office_corridor.xml',units='metres',origin='southwest floor corner',extent_m=[40,20,3],tx_position_m=[2,10,2.7],rx_height_m=1.5,receiver_regions=regions,frequency_hz=3.5e9,mother_view=[64,128],views=[[n,k] for n in [32,64] for k in [32,64,128]],antenna_spacing_wavelengths=.5,subcarrier_spacing_hz=30000,static=True,status='geometry prepared; path coverage depends on runtime tracing')
    (ROOT/'scene_config.json').write_text(json.dumps(config,indent=2)+'\n')
    print(f'Created {len(list(meshdir.glob("*.ply")))} meshes in {ROOT}')

def ensure_office_scene(folder):
    import fcntl
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'office_corridor.xml').exists() and (folder/'scene_config.json').exists():return
        _build_office_scene(folder)
