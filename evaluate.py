"""Tiled inference, foreground IoU and instance F1 at IoU > .5."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage import measure, morphology, segmentation


@torch.inference_mode()
def predict(model, image, tile=128, batch_size=8):
    h,w=image.shape[:2]
    x=torch.from_numpy(image.astype(np.float32).transpose(2,0,1)/255.)
    ph=max(tile, int(np.ceil(h/32))*32); pw=max(tile,int(np.ceil(w/32))*32)
    x=F.pad(x,(0,pw-w,0,ph-h),mode='replicate')
    # 50% overlap with positive Hann blending suppresses patch borders.
    def positions(n): return sorted(set(list(range(0,n-tile+1,tile//2))+[n-tile]))
    coords=[(y,z) for y in positions(ph) for z in positions(pw)]
    result=np.zeros((3,ph,pw),np.float32); weight=np.zeros((ph,pw),np.float32)
    win=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),.05).astype(np.float32)
    device=next(model.parameters()).device
    for i in range(0,len(coords),batch_size):
        points=coords[i:i+batch_size]
        batch=torch.stack([x[:,y:y+tile,z:z+tile] for y,z in points]).to(device)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            probs=model(batch).float().softmax(1).cpu().numpy()
        for (y,z),p in zip(points,probs):
            result[:,y:y+tile,z:z+tile]+=p*win
            weight[y:y+tile,z:z+tile]+=win
    return result[:,:h,:w]/weight[:h,:w]


def instances(probs, foreground=.5, interior=.5, min_size=16):
    fg=(probs[1]+probs[2])>foreground
    seeds=(probs[1]>interior)&fg
    seeds=morphology.remove_small_objects(seeds,min_size=4)
    markers=measure.label(seeds)
    # Components without interior seeds get one distance maximum as fallback.
    comps=measure.label(fg)
    next_id=int(markers.max())
    for region in measure.regionprops(comps):
        sl=region.slice; mask=comps[sl]==region.label
        if not np.any(markers[sl][mask]):
            dist=ndi.distance_transform_edt(mask)
            y,x=np.unravel_index(dist.argmax(),dist.shape)
            next_id+=1; markers[sl][y,x]=next_id
    pred=segmentation.watershed(probs[2]-probs[1],markers,mask=fg)
    ids,counts=np.unique(pred,return_counts=True)
    small_ids=ids[(counts<min_size)&(ids>0)]
    pred[np.isin(pred,small_ids)]=0
    return segmentation.relabel_sequential(pred)[0].astype(np.int32)


def metric(gt,pred):
    fg_gt=gt>0; fg_pred=pred>0
    intersection=np.logical_and(fg_gt,fg_pred).sum(); union=np.logical_or(fg_gt,fg_pred).sum()
    iou=float(intersection/union) if union else 1.
    # Official challenge convention: exclude any object in a 2-pixel border.
    def clear_boundary(a):
        a=a.copy(); border=np.ones(a.shape,bool); border[2:-2,2:-2]=False
        ids=np.unique(a[border]); ids=ids[ids>0]
        a[np.isin(a,ids)]=0
        return a
    gt=clear_boundary(gt); pred=clear_boundary(pred)
    gt=segmentation.relabel_sequential(gt)[0]; pred=segmentation.relabel_sequential(pred)[0]
    ng=int(gt.max()); npred=int(pred.max())
    if ng==0 or npred==0:
        tp=0
    else:
        # Only overlapping instance pairs can match. Avoid an ng x npred table:
        # dense microscopy can have tens of thousands of instances per image.
        area_g=np.bincount(gt.ravel(),minlength=ng+1)
        area_p=np.bincount(pred.ravel(),minlength=npred+1)
        keep=(gt>0)&(pred>0)
        codes=gt[keep].astype(np.int64)*(npred+1)+pred[keep]
        codes,counts=np.unique(codes,return_counts=True)
        rows=codes//(npred+1); cols=codes%(npred+1)
        scores=counts/np.maximum(1,area_g[rows]+area_p[cols]-counts)
        valid=scores>=.5
        graph=csr_matrix((np.ones(valid.sum(),np.int8),(rows[valid]-1,cols[valid]-1)),shape=(ng,npred))
        tp=int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum())
    fp=npred-tp; fn=ng-tp
    f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 1.
    return {'foreground_iou':iou,'instance_f1_05':f1,'tp':tp,'fp':fp,'fn':fn}
