import numpy as np,json,glob,statistics
from PIL import Image
for f in ['noop','random_macro','daytime','policy','ablation']:
 d=json.load(open(glob.glob('project/**/results/'+f+'.json',recursive=True)[0],encoding='utf8'));a=d.get('episodes',[]);print(f,len(a),statistics.median([v['survival_steps'] for v in a]) if a else '',sum(v['survived_day'] for v in a),list(d)[:6])
s=Image.new('RGB',(1200,630),'white')
for i,j in enumerate([75,77,79,80,81,82,85,86,87,88,89,90]):
 p=Image.open('inspection/lectures/lec7/%03d.jpg'%j);p.thumbnail((300,210));s.paste(p,(i%4*300,i//4*210))
s.save('brief/pages.jpg')
s=Image.new('RGB',(1100,660),'white')
for j,(path,ticks) in enumerate([('sprint18/47',[0,70,160,220,340,590,810,980,1350,1400]),('arena07/79215',[40,80,100,104,156,160,250,360,376,398]),('sprint18/47',[1500,2000,6000,6335,6700,7400,9100,11583,11640,11710])]):
 z=np.load('route3/'+path+'/frames.npz');a=z['frames'];b=z['ticks'];print(a.shape)
 for i,t in enumerate(ticks):
  k=np.argmin(abs(b.astype(int)-t));p=Image.fromarray(a[k]);p.save(f'brief/v{j}{i}.png');s.paste(p.resize((110,110)),(i%5*220,j*220+i//5*110))
s.save('brief/game.jpg')
