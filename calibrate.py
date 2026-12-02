"""Select watershed thresholds on internal validation, then evaluate once.

Grid and objective are fixed before looking at final tuning-set model scores.
No parameters of the trained neural network are updated.
"""
import argparse, itertools, json, shutil, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import GEViTFPN
from evaluate import predict, instances, metric


def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',default='prepared/manifest.json'); p.add_argument('--out',default='results'); p.add_argument('--validation-limit',type=int,default=20); args=p.parse_args()
    torch.set_num_threads(4)
    start=time.time()
    out=Path(args.out); manifest=json.loads(Path(args.manifest).read_text())
    model=GEViTFPN().cuda()
    checkpoint=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(checkpoint['model']); model.eval()
    validation=manifest['splits']['validation'][:args.validation_limit]
    cached=[]
    for item in validation:
        with np.load(item['cache']) as z: image,label=z['image'],z['label']
        cached.append((predict(model,image),label))
    grid=[]
    # Tie preference follows this prespecified order: foreground=.5 first,
    # interior=.5 first, min_size=16 first. Select solely on validation F1.
    for foreground,interior,min_size in itertools.product([.5,.4,.6],[.5,.4,.6,.7],[16,8,32]):
        values=[metric(gt,instances(probs,foreground,interior,min_size)) for probs,gt in cached]
        entry={'foreground':foreground,'interior':interior,'min_size':min_size,
               'validation_f1':float(np.mean([v['instance_f1_05'] for v in values])),
               'validation_iou':float(np.mean([v['foreground_iou'] for v in values]))}
        grid.append(entry)
        print('CALIBRATION',json.dumps(entry),flush=True)
    best=max(grid,key=lambda r:r['validation_f1'])
    record={'selected':best,'grid':grid,'selection_ids':[x['id'] for x in validation],
            'objective':'mean per-image instance F1 at IoU >= .5 on internal validation only',
            'model_checkpoint_epoch':checkpoint['epoch'],'weights_updated':False}
    (out/'postprocessing_selection.json').write_text(json.dumps(record,indent=2))
    for name in ['test_metrics.json','validation_metrics.json','summary.json']:
        if (out/name).exists() and not (out/('fixed_'+name)).exists(): shutil.copy(out/name,out/('fixed_'+name))
    summary=json.loads((out/'summary.json').read_text())
    for split in ['validation','test']:
        rows=[]
        for i,item in enumerate(manifest['splits'][split]):
            with np.load(item['cache']) as z: image,label=z['image'],z['label']
            probs=predict(model,image)
            pred=instances(probs,best['foreground'],best['interior'],best['min_size'])
            row=metric(label,pred); row['id']=item['id']; rows.append(row)
            if i<6:
                fig,axes=plt.subplots(1,3,figsize=(12,4))
                axes[0].imshow(image); axes[0].set_title('Input')
                axes[1].imshow(label,cmap='nipy_spectral',interpolation='nearest'); axes[1].set_title('Ground truth instances')
                axes[2].imshow(pred,cmap='nipy_spectral',interpolation='nearest'); axes[2].set_title(f"Prediction; F1={row['instance_f1_05']:.3f}")
                for ax in axes: ax.axis('off')
                fig.tight_layout(); fig.savefig(out/f'{split}_example_{i:02d}.png',dpi=140); plt.close(fig)
            if i%10==0: print('Calibrated',split,i+1,'/',len(manifest['splits'][split]),flush=True)
        aggregate={k:float(np.mean([r[k] for r in rows])) for k in ['foreground_iou','instance_f1_05']}
        aggregate['n_images']=len(rows)
        for k in ['tp','fp','fn']: aggregate[k]=sum(r[k] for r in rows)
        (out/f'{split}_metrics.json').write_text(json.dumps({'summary':aggregate,'per_image':rows,'postprocessing':best},indent=2))
        summary[split]=aggregate
    summary['postprocessing_selection']=record
    summary['calibration_elapsed_minutes']=(time.time()-start)/60
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('CALIBRATED FINAL',json.dumps({k:summary[k] for k in ['validation','test']}),flush=True)


if __name__=='__main__': main()
