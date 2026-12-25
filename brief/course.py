from PIL import Image
s=Image.new('RGB',(1200,1080),'white')
for i,(lec,j) in enumerate([(lec,j) for lec in [5,6] for j in range(1,161,10)]+[(7,j) for j in [31,34,41,45,54,60,63,66]]):
 p=Image.open('inspection/lectures/lec%d/%03d.jpg'%(lec,j));p.thumbnail((240,134));s.paste(p,(i%5*240,i//5*135))
s.save('brief/context.jpg')
