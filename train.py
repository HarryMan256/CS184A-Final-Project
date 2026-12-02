import argparse, json, random, time, platform
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import GEViTFPN, loss_fn
from data import Crops, target_map
from evaluate import predict, instances, metric


def plot_history(history,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x['epoch'] for x in history],[x['train_loss'] for x in history],label='Train combined loss')
    axes[0].plot([x['epoch'] for x in history],[1-x['validation_iou'] for x in history],label='Validation 1-IoU')
    axes[0].legend(); axes[0].set_xlabel('Epoch')
    axes[1].plot([x['epoch'] for x in history],[x['validation_iou'] for x in history],label='Foreground IoU')
    axes[1].plot([x['epoch'] for x in history],[x['validation_f1'] for x in history],label='Instance F1@0.5')
    axes[1].set_ylim(0,1); axes[1].legend(); axes[1].set_xlabel('Epoch')
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=160); plt.close(fig)


def evaluate(model,items,out,tag,limit=None,save_examples=6):
    model.eval(); rows=[]
    for idx,item in enumerate(items[:limit] if limit else items):
        with np.load(item['cache']) as z: image,label=z['image'],z['label']
        probs=predict(model,image); pred=instances(probs)
        scores=metric(label,pred); scores['id']=item['id']; rows.append(scores)
        if idx<save_examples:
            fig,axes=plt.subplots(1,3,figsize=(12,4))
            axes[0].imshow(image); axes[0].set_title('Input')
            axes[1].imshow(label,cmap='nipy_spectral',interpolation='nearest'); axes[1].set_title('Ground truth instances')
            axes[2].imshow(pred,cmap='nipy_spectral',interpolation='nearest'); axes[2].set_title(f"Prediction; F1={scores['instance_f1_05']:.3f}")
            for ax in axes: ax.axis('off')
            fig.tight_layout(); fig.savefig(out/f'{tag}_example_{idx:02d}.png',dpi=140); plt.close(fig)
        if idx%10==0: print(tag,idx+1,'/',min(len(items),limit or len(items)),flush=True)
    summary={k:float(np.mean([x[k] for x in rows])) for k in ['foreground_iou','instance_f1_05']}
    for k in ['tp','fp','fn']: summary[k]=sum(x[k] for x in rows)
    summary['n_images']=len(rows)
    (out/f'{tag}_metrics.json').write_text(json.dumps({'summary':summary,'per_image':rows},indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',default='prepared/manifest.json'); p.add_argument('--out',default='results'); p.add_argument('--minutes',type=float,default=95); p.add_argument('--epochs',type=int,default=100); p.add_argument('--steps',type=int,default=150); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--crop',type=int,default=128); args=p.parse_args()
    random.seed(184); np.random.seed(184); torch.manual_seed(184); torch.cuda.manual_seed_all(184)
    torch.set_num_threads(4)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(args.manifest).read_text()); splits=manifest['splits']
    assert torch.cuda.is_available(), 'Train this experiment on a Colab GPU'
    device=torch.device('cuda'); model=GEViTFPN().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,weight_decay=1e-5)
    scaler=torch.amp.GradScaler('cuda')
    config=vars(args)|{'seed':184,'torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'parameters':sum(x.numel() for x in model.parameters()),'protocol':manifest['protocol'],'architecture':'Official GE-ViT p4m/D4 local attention + pointwise group FPN','loss':'soft foreground Jaccard + weighted 3-class cross entropy','group_elements':8}
    (out/'config.json').write_text(json.dumps(config,indent=2)); print(json.dumps(config,indent=2),flush=True)
    loader=DataLoader(Crops(splits['train'],args.crop,args.steps*args.batch_size),batch_size=args.batch_size,num_workers=2,pin_memory=True,persistent_workers=True)
    start=time.time(); history=[]; best=-1; stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for step,(image,target) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            image=image.to(device); target=target.to(device)
            with torch.autocast('cuda'):
                logits=model(image); loss,_=loss_fn(logits,target)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss {loss}')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer); scaler.update(); losses.append(loss.item())
            if step%25==0: print(f'epoch {epoch} step {step}/{args.steps} loss {loss.item():.4f} elapsed {(time.time()-start)/60:.1f}min',flush=True)
            if time.time()-start>args.minutes*60: break
        # Fixed, deterministic validation subset for timely epoch feedback.
        val=evaluate(model,splits['validation'],out,'validation_progress',limit=20,save_examples=0)
        record={'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_iou':val['foreground_iou'],'validation_f1':val['instance_f1_05'],'elapsed_minutes':(time.time()-start)/60}
        history.append(record); print('EPOCH',json.dumps(record),flush=True)
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'config':config,'epoch':epoch,'history':history}
        torch.save(checkpoint,out/'last.pt')
        if val['foreground_iou']>best+1e-4:
            best=val['foreground_iou']; stale=0; torch.save(checkpoint,out/'best.pt')
        else: stale+=1
        (out/'history.json').write_text(json.dumps(history,indent=2)); plot_history(history,out)
        if stale>=12 or time.time()-start>args.minutes*60: break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model'])
    validation=evaluate(model,splits['validation'],out,'validation')
    test=evaluate(model,splits['test'],out,'test')
    result={'validation':validation,'test':test,'protocol':manifest['protocol'],'elapsed_minutes':(time.time()-start)/60,'best_selection_iou':best}
    (out/'summary.json').write_text(json.dumps(result,indent=2)); print('FINAL',json.dumps(result),flush=True)


if __name__=='__main__': main()
