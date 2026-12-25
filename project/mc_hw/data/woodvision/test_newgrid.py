import numpy as np
from PIL import Image, ImageDraw
from woodvision.env import make_wood_env, frame_state, frame_grid
from woodvision.geometry import relative_logs, visible_logs, trunk_boxes, make_annotation

env = make_wood_env(51001)
try:
    obs = env.reset()
    st = frame_state(obs)
    g = frame_grid(obs)
    # derive offset from raw state exactly like mc_rl.privileged.extract
    px, py, pz = st['x'], st['y'], st['z']
    off = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz])
    print('GRID', g.shape, 'nonzero', int((g != 1).sum()), 'logs', len(relative_logs(g, off)),
          'state', st, 'offset', off, flush=True)
    one = visible_logs(g, off, st['yaw'], st['pitch'])
    boxes = trunk_boxes(g, off, st['yaw'], st['pitch'])
    print('VISIBLE', len(one), 'BOXES', boxes, flush=True)
    im = Image.fromarray(np.asarray(obs['pov']).copy())
    d = ImageDraw.Draw(im)
    for o in make_annotation(boxes):
        d.rectangle(o['xyxy'], outline=(255, 0, 0), width=1)
    im.save('data/woodvision/smoke/newgrid_51001_overlay.png')
    Image.fromarray(np.asarray(obs['pov'])).save('data/woodvision/smoke/newgrid_51001.png')
    np.savez_compressed('data/woodvision/smoke/newgrid_51001.npz', image=np.asarray(obs['pov']),
                        grid=g, grid_offset=off, yaw=st['yaw'], pitch=st['pitch'],
                        x=st['x'], y=st['y'], z=st['z'])
finally:
    env.close()
