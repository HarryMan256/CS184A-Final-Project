"""Numerical checks of the actual architecture and instance scorer."""
import argparse, json, time
import numpy as np
import torch
from model import GEViTFPN, loss_fn
from evaluate import metric


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--checkpoint'); args=parser.parse_args()
    torch.manual_seed(184); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=GEViTFPN().to(device)
    if args.checkpoint:
        checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(checkpoint['model'])
    x=torch.rand(2,3,128,128,device=device)
    target=torch.randint(0,3,(2,128,128),device=device)
    t=time.time(); y=model(x); loss,_=loss_fn(y,target); loss.backward()
    assert y.shape==(2,3,128,128)
    assert torch.isfinite(y).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        a=model(x[:1]); r=torch.rot90(model(torch.rot90(x[:1],1,(-2,-1))),-1,(-2,-1)); f=model(x[:1].flip([-1])).flip([-1])
    rotation_error=(a-r).abs().max().item(); reflection_error=(a-f).abs().max().item()
    assert rotation_error<1e-4 and reflection_error<1e-4
    gt=np.zeros((32,32),np.int32); gt[6:12,6:12]=1; gt[18:24,18:24]=2
    empty=np.zeros_like(gt)
    assert metric(gt,gt)['instance_f1_05']==1
    assert metric(gt,empty)['fn']==2 and metric(gt,empty)['instance_f1_05']==0
    assert metric(empty,gt)['fp']==2 and metric(empty,gt)['instance_f1_05']==0
    assert metric(empty,empty)['instance_f1_05']==1
    border=gt.copy(); border[:4,20:24]=3
    assert metric(border,gt)['instance_f1_05']==1
    # A 6x3 prediction within a 6x6 object has exactly 0.5 IoU and must match.
    half=empty.copy(); half[6:12,6:9]=1
    single=empty.copy(); single[6:12,6:12]=1
    assert metric(single,half)['tp']==1
    dense=np.zeros((404,404),np.int32)
    yy,xx=np.indices((100,100))
    dense[2:402:4,2:402:4]=yy*100+xx+1
    assert metric(dense,dense)['instance_f1_05']==1
    result={'device':str(device),'checkpoint':args.checkpoint,'parameters':sum(p.numel() for p in model.parameters()),'rotation_max_error':rotation_error,'reflection_max_error':reflection_error,'finite_gradients':True,'metric_regressions':'passed','seconds':time.time()-t}
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
