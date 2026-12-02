"""Run the trained cell segmentation model on a new image."""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
import tifffile
import torch
from data import read_image
from model import GEViTFPN
from evaluate import predict, instances


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='results/best.pt')
    p.add_argument('--image',required=True); p.add_argument('--output',required=True)
    p.add_argument('--postprocessing',default='results/postprocessing_selection.json')
    p.add_argument('--max-dim',type=int,default=1024)
    args=p.parse_args(); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=GEViTFPN().to(device)
    model.load_state_dict(torch.load(args.checkpoint,map_location=device,weights_only=False)['model']); model.eval()
    image=read_image(args.image); h,w=image.shape[:2]
    factor=min(1.,args.max_dim/max(h,w))
    if factor<1: image=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
    setting={'foreground':.5,'interior':.5,'min_size':16}
    if Path(args.postprocessing).exists():
        chosen=json.loads(Path(args.postprocessing).read_text())['selected']
        setting={key:chosen[key] for key in setting}
    probs=predict(model,(image*255).astype(np.uint8))
    pred=instances(probs,**setting)
    if pred.shape!=(h,w): pred=cv2.resize(pred,(w,h),interpolation=cv2.INTER_NEAREST)
    target=Path(args.output); target.parent.mkdir(parents=True,exist_ok=True)
    tifffile.imwrite(target,pred.astype(np.uint32),compression='zlib')
    print(json.dumps({'output':str(target),'shape':list(pred.shape),'instances':len(np.unique(pred))-int(0 in pred),'device':str(device),'inference_scale':factor,'postprocessing':setting}))


if __name__=='__main__': main()
