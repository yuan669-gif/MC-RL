from pathlib import Path
from pypdf import PdfReader
from PIL import Image,ImageDraw
root=Path(__file__).parent;out=root/'inspection/lectures';out.mkdir(exist_ok=True)
for path in sorted(root.glob('Lec *.pdf')):
    name='lec'+path.name.split()[1];doc=PdfReader(path)
    dest=out/name;dest.mkdir(exist_ok=True)
    tiles=[]
    for i,page in enumerate(doc.pages):
        im=page.images[0].image.convert('RGB')
        im.thumbnail((1280,800));im.save(dest/('%03d.jpg'%(i+1)),quality=85)
        thumb=im.copy();thumb.thumbnail((300,180))
        tile=Image.new('RGB',(300,202),'white');tile.paste(thumb,(0,0));ImageDraw.Draw(tile).text((4,183),'%s PDF page %d'%(name,i+1),fill='black');tiles.append(tile)
    for start in range(0,len(tiles),30):
        sheet=Image.new('RGB',(1500,1212),'#bbbbbb')
        for j,tile in enumerate(tiles[start:start+30]):sheet.paste(tile,((j%5)*300,(j//5)*202))
        sheet.save(out/('%s_sheet_%02d.jpg'%(name,start//30+1)),quality=90)
    print(name,len(tiles),'rendered',flush=True)
