"""Evaluate the fixed trained checkpoint on the 50 released public test images."""
import json
from pathlib import Path
import cv2
import numpy as np
import tifffile
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import read_image
from model import GEViTFPN
from evaluate import predict, instances, metric


def main():
    torch.set_num_threads(4)
    root=Path('public_test'); out=Path('results')
    selection=json.loads((out/'postprocessing_selection.json').read_text())['selected']
    checkpoint=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
    model=GEViTFPN().cuda(); model.load_state_dict(checkpoint['model']); model.eval()
    labels=sorted((root/'labels').glob('*_label.tiff'))
    assert len(labels)==50,len(labels)
    images={p.stem:p for p in (root/'images').iterdir()}
    ours=[]; reference=[]; rows=[]
    for i,path in enumerate(labels):
        identity=path.stem.removesuffix('_label')
        image=read_image(images[identity]); gt=tifffile.imread(path).astype(np.int32)
        baseline=tifffile.imread(root/'1st_osilab_seg'/path.name).astype(np.int32)
        assert image.shape[:2]==gt.shape==baseline.shape
        h,w=gt.shape; factor=min(1.,1024/max(h,w))
        if factor<1:
            size=(max(1,round(w*factor)),max(1,round(h*factor)))
            image=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
            gt=cv2.resize(gt,size,interpolation=cv2.INTER_NEAREST)
            baseline=cv2.resize(baseline,size,interpolation=cv2.INTER_NEAREST)
        image=(image*255).astype(np.uint8)
        probs=predict(model,image)
        pred=instances(probs,selection['foreground'],selection['interior'],selection['min_size'])
        a=metric(gt,pred); b=metric(gt,baseline); ours.append(a); reference.append(b)
        rows.append({'id':identity,'ours':a,'released_winner':b,'original_shape':[h,w],'scale':factor})
        if i<6:
            fig,axes=plt.subplots(1,4,figsize=(14,4))
            for ax,array,title in zip(axes,[image,gt,pred,baseline],['Input','Ground truth',f"GE-ViT F1={a['instance_f1_05']:.3f}",f"Released winner F1={b['instance_f1_05']:.3f}"]):
                ax.imshow(array,cmap='nipy_spectral' if array.ndim==2 else None,interpolation='nearest'); ax.set_title(title); ax.axis('off')
            fig.tight_layout(); fig.savefig(out/f'public_test_example_{i:02d}.png',dpi=140); plt.close(fig)
        if i%5==0: print('Public test',i+1,'/ 50',flush=True)
    def summarize(values):
        result={key:float(np.mean([r[key] for r in values])) for key in ['foreground_iou','instance_f1_05']}
        result['n_images']=len(values)
        return result
    result={'ours':summarize(ours),'released_winner':summarize(reference),'per_image':rows,
            'checkpoint_epoch':checkpoint['epoch'],'postprocessing':selection,
            'source':'https://zenodo.org/records/10719375/preview/Testing.zip?include_deleted=0',
            'protocol':'50 released public OpenTest images only. No whole-slide images or hidden test images. All selection is based on internal training holdout; model and thresholds fixed before this evaluation. Max dimension 1024; winner masks resized with nearest neighbor.',
            'reference':'Released 1st_osilab_seg masks included in the official test archive; no additional model trained or run. Training compute, source inference resolution and architecture differ.'}
    (out/'public_test_metrics.json').write_text(json.dumps(result,indent=2))
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(2); width=.35
    keys=['foreground_iou','instance_f1_05']
    ax.bar(x-width/2,[result['ours'][key] for key in keys],width,label='GE-ViT + FPN')
    ax.bar(x+width/2,[result['released_winner'][key] for key in keys],width,label='Released winning masks')
    ax.set_xticks(x,['Foreground IoU','Instance F1 @ 0.5']); ax.set_ylim(0,1); ax.legend(); fig.tight_layout(); fig.savefig(out/'public_test_comparison.png',dpi=180); plt.close(fig)
    print('PUBLIC TEST FINAL',json.dumps({k:result[k] for k in ['ours','released_winner']}),flush=True)


if __name__=='__main__': main()
