from pathlib import Path
import torch,json,hashlib
p=Path('/home/nxz/mc_hw/experiments/food_tools');f=p/'frozen/hunting_detection_01';r=p/'runs/hunting_detection_02'
for root,detector in [(f,'detector.pt'),(r,'baseline/selected_detector.pt')]:
 if root==f:
  base=root/'baseline.pt';mask=root/'mask.pt';data=torch.load(root/detector,map_location='cpu')
 else:
  base=root/'baseline/model.pt';mask=root/'baseline/mask.pt';data=torch.load(f/'detector.pt',map_location='cpu')
 m=torch.load(mask,map_location='cpu');m['baseline_checkpoint']=str(base);torch.save(m,mask);data['baseline_checkpoint']=str(base);data['mask_checkpoint']=str(mask);torch.save(data,root/detector)
manifest=dict(selected_by_user=True,source_experiment='hunting_detection_01',entry=str(p/'submission_hunt_detection.py'),weights={name:hashlib.sha256((f/name).read_bytes()).hexdigest() for name in ['detector.pt','baseline.pt','mask.pt']},controlled_results=json.loads((f/'results/summary.json').read_text()),final_submission_integration=False)
(f/'manifest.json').write_text(json.dumps(manifest,indent=2));d=json.loads((p/'active_strategy.json').read_text());d.update(food_stage='user-selected detection hunting, frozen development entry',hunting_selected_entry='submission_hunt_detection.py',hunting_selected_checkpoint=str(f/'detector.pt'),hunting_selected_manifest=str(f/'manifest.json'),current_hunting_experiment=str(r),current_hunting_design='same detection/tracking/controller; 20-epoch detector fine-tuning only');(p/'active_strategy.json').write_text(json.dumps(d,indent=2));print('FROZEN_SELECTED',manifest['weights'])
