from PIL import Image,ImageOps
import glob
for pat,n,w,h in [('inspection/lectures/lec7*jpg','lec',500,340),('brief/image*png','logo',420,150),('inspection/image*png','hw',330,170)]:
 files=sorted(glob.glob(pat)); cols=2 if n!='hw' else 4
 img=Image.new('RGB',(cols*w,h*((len(files)+cols-1)//cols)),'#cccccc')
 for i,f in enumerate(files):
  p=Image.open(f).convert('RGBA');p.thumbnail((w-3,h-3));img.paste(p,((i%cols)*w,(i//cols)*h),p)
 img.save('brief/'+n+'.jpg')
