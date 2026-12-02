"""Score released challenge baseline masks. No model training or inference."""
import argparse, io, json, zipfile
from pathlib import Path
import cv2
import numpy as np
import tifffile
from data import discover
from evaluate import metric

URL='https://raw.githubusercontent.com/JunMa11/NeurIPS-CellSeg/3128e9605f3e079d22f9084e25ea62561688184b/baseline_seg.zip'


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/Tuning'); p.add_argument('--baseline',default='official_baseline.zip'); p.add_argument('--out',default='results'); args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    pairs=discover(args.data); rows=[]; native=[]
    with zipfile.ZipFile(args.baseline) as z:
        names={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
        for i,item in enumerate(pairs):
            name=item['id']+'_label.tiff'
            if name not in names: raise ValueError(f'Missing baseline mask {name}')
            gt=tifffile.imread(item['label']).squeeze().astype(np.int32)
            pred=tifffile.imread(io.BytesIO(z.read(names[name]))).astype(np.int32)
            assert gt.shape==pred.shape, (name,gt.shape,pred.shape)
            raw=metric(gt,pred); raw['id']=item['id']; native.append(raw)
            h,w=gt.shape; factor=min(1.,1024/max(h,w))
            if factor<1:
                size=(max(1,round(w*factor)),max(1,round(h*factor)))
                gt=cv2.resize(gt,size,interpolation=cv2.INTER_NEAREST)
                pred=cv2.resize(pred,size,interpolation=cv2.INTER_NEAREST)
            row=metric(gt,pred); row['id']=item['id']; rows.append(row)
            if i%10==0: print('Released baseline',i+1,'/',len(pairs),flush=True)
    def summarize(values):
        result={k:float(np.mean([r[k] for r in values])) for k in ['foreground_iou','instance_f1_05']}
        result['n_images']=len(values)
        return result
    result={'model':'Official challenge released baseline prediction masks','source':URL,'training_performed':False,'inference_performed':False,'summary':summarize(rows),'native_resolution_summary':summarize(native),'per_image':rows,'native_resolution_per_image':native,'protocol':'All 101 official tuning images; comparison masks scored after nearest-neighbor resizing to max dimension 1024.','note':'Baseline training details and exact architecture of the released archive are not fully specified. Baseline masks were inferred at their source resolution. Not a controlled architecture ablation or official test result.'}
    (out/'baseline_metrics.json').write_text(json.dumps(result,indent=2)); print('BASELINE',json.dumps(result['summary']),flush=True)


if __name__=='__main__': main()
