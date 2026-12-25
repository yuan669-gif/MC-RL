from pathlib import Path
import inspect,shutil
import minerl
root=Path('/mnt/d/2027-1/AI/Assignment2')
out=root/'diagnostics/crosshair_alignment_20261210/source';out.mkdir(parents=True,exist_ok=True)
base=Path(minerl.__file__).parent
java=base/'Malmo/Minecraft/src/main/java/com/microsoft/Malmo'
for relative in ['MissionHandlers/ObservationFromRayImplementation.java','MissionHandlers/VideoProducerImplementation.java','Client/VideoHook.java','Client/VideoProducedObserver.java']:
    path=java/relative;shutil.copyfile(path,out/path.name)
for path in (base/'env').glob('*.py'):
    shutil.copyfile(path,out/path.name)
for path in (out/'ObservationFromRayImplementation.java',out/'VideoHook.java'):
    print('SOURCE',path.name)
    lines=path.read_text().splitlines()
    for i,line in enumerate(lines):
        if any(s in line for s in ['rayTrace','getLook','getPosition','partialTicks','LineOfSight','hitVec','renderWorld','fov','camera','glReadPixels']):
            print('%d: %s'%(i+1,line))
for path in out.glob('*.py'):
    lines=path.read_text().splitlines()
    for i,line in enumerate(lines):
        if any(s in line for s in ['pov =','json.loads','def step','def _process_observation','recv_message']):
            print(path.name,'%d: %s'%(i+1,line))
