import torch
from train_wood_crosshair import CrosshairNet,targets
torch.set_num_threads(1)
rows=[{'provenance':{'ray':ray},'state_after':{'log':100}} for ray in
      [None,dict(hit='block',type='log',distance=3),dict(hit='block',type='log',distance=5),
       dict(hit='block',type='leaves',distance=1),dict(hit='entity',type='Cow',distance=1)]]
assert targets(rows).tolist()==[0,1,0,0,0]
model=CrosshairNet();pov=torch.randint(0,256,(5,64,64,3),dtype=torch.uint8)
logits=model(pov);assert logits.shape==(5,)
changed=pov.clone();changed[:,:16]=0;changed[:,48:]=0;changed[:,:,:16]=0;changed[:,:,48:]=0
torch.testing.assert_close(model(changed),logits)
torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(targets(rows))).backward()
assert torch.isfinite(model.net[0].weight.grad).all()
print('CROSSHAIR_SMOKE_OK pre-action target boundaries; RGB-only crop; finite gradients')
