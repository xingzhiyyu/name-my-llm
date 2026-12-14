import tempfile
import torch
from pathlib import Path
from data import cached
from model import Classifier
from marks import Marker
(xs,y),_,labels=cached('val')
model=Classifier('base',labels).cuda().eval()
marker=Marker('base/spm.model')
sample="However, I’m\tjust  here\nfor ² \U00010fff."
seq,cut=marker.encode(sample)
assert not cut and [i for i,x,s in seq][1:-1]==marker.sp.encode(sample)
assert {1,2,3,5,7} <= {s for i,x,s in seq}
features=torch.nn.utils.rnn.pad_sequence([*xs[:7],torch.tensor(seq)],batch_first=True).cuda()
ids=features[:,:,0].contiguous()
with torch.no_grad():
    z=model(features)
    torch.testing.assert_close(z,model.net(input_ids=ids,attention_mask=ids.ne(0).long()).logits)
model.train()
opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True)
long=torch.nn.functional.pad(features,(0,0,0,512-features.shape[1]))
with torch.autocast('cuda',dtype=torch.bfloat16):
    loss=torch.nn.functional.cross_entropy(model(long).float(),y[:8].cuda())
loss.backward()
for table in [model.lex,model.surface]:
    assert table.weight.grad.abs().sum()>0 and table.weight.grad[0].abs().sum()==0
opt.step()
print('8x512 peak GB',torch.cuda.max_memory_allocated()/1e9, 'loss',loss.item())
with tempfile.TemporaryDirectory() as tmp,torch.no_grad():
    model.eval().save(Path(tmp))
    copy=Classifier(tmp,labels).cuda().eval()
    torch.testing.assert_close(copy(features),model(features))
print('SMOKE_OK')
