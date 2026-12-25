from PIL import Image
import zipfile,xml.etree.ElementTree as ET
z=zipfile.ZipFile('brief/生存决策.pptx')
s=Image.new('RGB',(1060,1812),'#aaaaaa')
for i in range(12):
 p=Image.open('brief/s%d.png'%i);p.thumbnail((528,300));s.paste(p,(530*(i%2),302*(i//2)))
 text=''.join(n.text or '' for n in ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{i+1}.xml')).iter() if n.tag.endswith('}t'))
 assert 'Sources' in text and 'object Object' not in text,text
s.save('brief/qa.png')

