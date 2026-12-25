"""Windows Tk viewer and WSL MineRL worker for manual exploration of seed 23."""
import os, sys, json, time, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / 'logs/play23.log'
KEYS = {'w':'forward','s':'back','a':'left','d':'right','space':'jump',
        'shift_l':'sneak','shift_r':'sneak','control_l':'sprint','control_r':'sprint',
        'attack':'attack','use':'use'}

def worker():
    pipe = os.fdopen(os.dup(1), 'wb')
    os.dup2(2,1)
    import numpy as np
    import cv2
    sys.path.insert(0,str(ROOT/'upstream'))
    from survive_day import make_env
    from survive_day.survive_specs import require_java8
    require_java8()
    env = make_env(23,action_repeat=1,strip_reward=True,resolution=(384,288))
    try:
        obs = env.reset()
        done = False
        for tick in range(24001):
            loc, life = obs['location_stats'],obs['life_stats']
            xyz = [float(loc[k]) for k in ('xpos','ypos','zpos')]
            meta = dict(t=tick,xyz=xyz,hp=float(life['life']),food=float(life['food']),
                        logs=int(obs['inventory']['log']),done=bool(done))
            if tick==0 or tick%1000==0:print('FRAME',meta,flush=True)
            jpg=cv2.imencode('.jpg',obs['pov'][:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()
            header=json.dumps(meta).encode()
            if tick==0:pipe.write(b'MC23_READY\n')
            pipe.write(struct.pack('<II',len(header),len(jpg))+header+jpg)
            pipe.flush()
            if done:break
            line=sys.stdin.buffer.readline()
            if not line:break
            keys,dx,dy=json.loads(line)
            action=env.action_space.no_op()
            for k in keys:
                if k in KEYS:action[KEYS[k]]=1
            action['camera']=np.clip([dy*.16,dx*.16],-90,90).astype(np.float32)
            obs,_,done,_=env.step(action)
    finally:
        env.close()
        print('CLOSED',flush=True)

def viewer():
    import tkinter as tk
    import threading, subprocess, queue, io, ctypes
    from PIL import Image, ImageTk
    ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    root.title('MineRL   |   Seed 23   |   手动探索')
    root.configure(bg='#142023')
    w=min(1152, int((root.winfo_screenheight()-180)*4/3),root.winfo_screenwidth()-50)//8*8
    h=w*3//4
    def label(text):
        item=tk.Label(root,text=text,bg='#142023',fg='#eef7e4',font=('Microsoft YaHei UI',11),pady=6)
        item.pack()
        return item
    status=label('MineRL   /   23 号地图     正在启动 Minecraft…')
    canvas=tk.Canvas(root,width=w,height=h,highlightthickness=0,bg='#253438')
    canvas.pack()
    picture=canvas.create_image(0,0,anchor='nw')
    for color,size in (('black',3),('white',1)):
        for x,y in ((8,0),(0,8)):
            canvas.create_line(w//2-x,h//2-y,w//2+x,h//2+y,fill=color,width=size)
    bar=canvas.create_rectangle(0,h-56,w,h,fill='#142023',outline='')
    prompt=canvas.create_text(w//2,h-28,text='正在生成地图，请稍候…',fill='white',font=('Microsoft YaHei UI',14))
    label('WASD 移动    空格 跳跃    Ctrl 疾跑    Shift 潜行    左键 挖掘    右键 使用    Esc 暂停并释放鼠标')
    cmd=['wsl.exe','-d','Ubuntu-22.04','--cd',str(ROOT),'--exec','bash','-lc',
         'exec 2>>logs/play23_worker.log; source /home/nxz/mc_hw/activate_mc.sh >&2 && exec xvfb-run -a python -B -u play_seed23.py --worker']
    log=LOG.open('ab',buffering=0)
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    frames=queue.Queue()
    active=False
    ready=False
    finished=False
    held=set()
    taps=set()
    delta=[0,0]
    last=0
    def read():
        try:
            prefix=bytearray()
            while not prefix.endswith(b'MC23_READY\n'):
                ch=proc.stdout.read(1)
                if not ch or len(prefix)>8192:
                    raise RuntimeError(bytes(prefix[:500]))
                prefix.extend(ch)
            while True:
                a,b=struct.unpack('<II',proc.stdout.read(8))
                if a>4096 or b>2000000:raise ValueError('unexpected frame size')
                info=json.loads(proc.stdout.read(a))
                im=Image.open(io.BytesIO(proc.stdout.read(b))).resize((w,h),Image.Resampling.BILINEAR)
                frames.put((info,im))
                if info['done']:return
        except Exception as exc:
            print('Pipe ended',repr(exc),flush=True)
            frames.put((None,None))
    def center():
        ctypes.windll.user32.SetCursorPos(canvas.winfo_rootx()+w//2,canvas.winfo_rooty()+h//2)
    def pause(event=None):
        nonlocal active
        active=False
        held.clear()
        taps.clear()
        delta[:]=[0,0]
        canvas.configure(cursor='')
        if ready and not finished:canvas.itemconfigure(prompt,text='已暂停    点击画面继续')
        for item in (bar,prompt):canvas.itemconfigure(item,state='normal')
    def press(k):
        if active:
            held.add(k)
            taps.add(k)
    def click(e):
        nonlocal active
        if finished:return
        if active:press('attack')
        elif ready:
            canvas.focus_set()
            active=True
            canvas.configure(cursor='none')
            for item in (bar,prompt):canvas.itemconfigure(item,state='hidden')
            center()
    def motion(e):
        if not active:return
        x,y=canvas.winfo_pointerxy()
        dx=x-canvas.winfo_rootx()-w//2
        dy=y-canvas.winfo_rooty()-h//2
        if dx or dy:
            delta[0]+=dx
            delta[1]+=dy
            center()
    def pump():
        nonlocal ready,last,finished
        if not frames.empty():
            info,im=frames.get_nowait()
            if info is None:
                finished=True
                pause()
                canvas.itemconfigure(prompt,text='游戏已断开，请查看 logs/play23.log')
                return
            canvas.photo=ImageTk.PhotoImage(im)
            canvas.itemconfigure(picture,image=canvas.photo)
            x,y,z=info['xyz']
            status.config(text=f"Seed 23     XYZ   {x:.1f}   {y:.1f}   {z:.1f}      生命 {info['hp']:.0f}      饱食度 {info['food']:.0f}      原木 {info['logs']}      刻 {info['t']}")
            ready=True
            if not info['t']:
                canvas.itemconfigure(prompt,text='点击画面接管键盘和鼠标    Esc 暂停')
                print('WINDOW_READY',info,flush=True)
                root.lift()
            if info['done']:
                finished=True
                pause()
                canvas.itemconfigure(prompt,text='本局已结束，可以关闭窗口')
                return
        if active and ready and time.monotonic()-last>=.049:
            proc.stdin.write((json.dumps([list(held|taps),*delta])+'\n').encode())
            proc.stdin.flush()
            delta[:]=[0,0]
            taps.clear()
            ready=False
            last=time.monotonic()
        root.after(5,pump)
    root.bind('<KeyPress>',lambda e:pause() if e.keysym=='Escape' else press(e.keysym.lower()))
    root.bind('<KeyRelease>',lambda e:held.discard(e.keysym.lower()))
    canvas.bind('<Button-1>',click)
    canvas.bind('<ButtonRelease-1>',lambda e:held.discard('attack'))
    canvas.bind('<Button-3>',lambda e:press('use'))
    canvas.bind('<ButtonRelease-3>',lambda e:held.discard('use'))
    canvas.bind('<Motion>',motion)
    canvas.bind('<FocusOut>',pause)
    threading.Thread(target=read,daemon=True).start()
    root.after(5,pump)
    try:root.mainloop()
    finally:
        proc.stdin.close()
        if not proc.poll() and not frames.qsize() and finished:
            proc.stdout.close()
        proc.wait()
        log.close()

if __name__=='__main__':
    if '--worker' in sys.argv:worker()
    else:
        (ROOT/'logs').mkdir(exist_ok=True)
        sys.stdout=sys.stderr=LOG.open('a',encoding='utf-8',buffering=1)
        viewer()
