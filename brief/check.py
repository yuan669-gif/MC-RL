import glob,zipfile,json,re,xml.etree.ElementTree as ET,io
from PIL import Image
for i in [5,6,7]:
 d=json.load(open('inspection/lectures/lec%d.json'%i,encoding='utf8'))
 print(i,[(v['page'],v['text'].strip()[:24]) for v in d if re.search('模仿|克隆|DAgger|PPO|DAPG|策略梯度|Imitation',v['text'],re.I)][:18])
z=zipfile.ZipFile(glob.glob('20261124*.pptx')[0])
for f in sorted(z.namelist()):
 if re.match('ppt/slides/slide[0-9]+.xml',f):
  s=''.join(x.text or '' for x in ET.fromstring(z.read(f)).iter() if x.tag.endswith('}t'))
  if re.search('路线|展示|报告|汇报',s):print(f[16:-4],s[:260])
z=zipfile.ZipFile(glob.glob('批量*/ppt模板/*2022*/2*/*16*.pptx')[0])
for f in z.namelist():
 if f.startswith('ppt/media/'):
  try:
   im=Image.open(io.BytesIO(z.read(f)));print(f,im.size);im.save('brief/'+f.split('/')[-1])
  except:pass
