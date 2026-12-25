from pathlib import Path
import sys,json
r=Path(sys.argv[1]);result={}
for split in ['natural_train','natural_validation']:
 f=r/split/'diagnostics.json';rows=json.loads(f.read_text()) if f.exists() else [];result[split]=dict(worlds=len(rows),positive=sum(x['positive'] for x in rows),negative=sum(x['negative'] for x in rows))
a,b=result['natural_train'],result['natural_validation'];passed=a['worlds']>=6 and b['worlds']>=3 and a['positive']>=100 and b['positive']>=40 and a['negative']>=80 and b['negative']>=40;result['passed']=passed;(r/'coverage.json').write_text(json.dumps(result,indent=2));print(result,flush=True);sys.exit(0 if passed else 2)
