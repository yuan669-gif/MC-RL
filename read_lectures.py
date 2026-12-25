from pathlib import Path
import json
from pypdf import PdfReader
root=Path(__file__).parent
out=root/'inspection/lectures';out.mkdir(parents=True,exist_ok=True)
manifest=[]
for path in sorted(root.glob('Lec *.pdf')):
    doc=PdfReader(path);pages=[]
    for i,page in enumerate(doc.pages):
        text=page.extract_text() or ''
        pages.append(dict(page=i+1,chars=len(text),text=text))
    name=path.name.split()[1]
    (out/('lec'+name+'.json')).write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/('lec'+name+'.txt')).write_text('\n\n'.join('=== PAGE %d ===\n%s'%(p['page'],p['text']) for p in pages),encoding='utf-8')
    manifest.append(dict(file=path.name,pages=len(doc.pages),text_chars=sum(p['chars'] for p in pages),empty_pages=[p['page'] for p in pages if p['chars']<30]))
print(json.dumps(manifest,ensure_ascii=False,indent=2))
