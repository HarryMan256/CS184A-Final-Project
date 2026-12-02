"""Image-level splits; never split patches from one image across partitions."""
import json
from pathlib import Path
import random
from collections import OrderedDict
import cv2
import numpy as np
import tifffile
import torch
from skimage.segmentation import find_boundaries


def read_image(path):
    p = Path(path)
    a = tifffile.imread(p) if p.suffix.lower() in ('.tif', '.tiff') else cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f'Cannot read {p}')
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[0] <= 4 and a.shape[-1] > 4:
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    a = a[..., :3]
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, -1)
    if a.shape[-1] == 2:
        a = np.concatenate([a, a[..., :1]], -1)
    a = np.nan_to_num(a.astype(np.float32))
    lo = np.percentile(a, 1, axis=(0, 1), keepdims=True)
    hi = np.percentile(a, 99, axis=(0, 1), keepdims=True)
    return np.clip((a-lo)/(hi-lo+1e-6), 0, 1)


def discover(root):
    root = Path(root)
    files = [p for p in root.rglob('*') if p.is_file() and not p.name.startswith('.') and '__MACOSX' not in str(p)]
    labels = [p for p in files if p.suffix.lower() in ('.tif', '.tiff') and ('label' in p.stem.lower() or 'label' in p.parent.name.lower())]
    pairs = []
    images = [p for p in files if p.suffix.lower() in ('.tif','.tiff','.png','.jpg','.jpeg','.bmp') and p not in labels]
    by_stem = {}
    for p in images:
        by_stem.setdefault(p.stem, []).append(p)
    for label in sorted(labels):
        stem = label.stem.removesuffix('_label').removesuffix('_labels').removesuffix('_mask')
        candidates = by_stem.get(stem, [])
        # Choose matching archive partition, never silently cross train/tuning.
        if len(candidates) > 1:
            candidates = [p for p in candidates if p.parent.parent == label.parent.parent]
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous or absent image for {label}: {candidates}')
        pairs.append({'image':str(candidates[0]), 'label':str(label), 'id':stem})
    if not pairs:
        raise ValueError(f'No image/label pairs under {root}')
    return pairs


def prepare(root, out):
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    pairs=discover(root)
    train=[p for p in pairs if 'train' in p['image'].lower()]
    tuning=[p for p in pairs if 'tun' in p['image'].lower()]
    if not train:
        train=pairs; tuning=[]
    rng=random.Random(184); rng.shuffle(train)
    if tuning:
        n=max(1, round(len(train)*.1))
        split={'train':train[n:], 'validation':train[:n], 'test':tuning}
        protocol='Train image holdout for selection; released official tuning labels for final evaluation.'
    else:
        n=max(1, round(len(train)*.1))
        split={'train':train[2*n:], 'validation':train[n:2*n], 'test':train[:n]}
        protocol='Seeded 80/10/10 labeled training image split; official tuning/test labels unavailable. Not an official challenge test score.'
    seen=set()
    for name, items in split.items():
        for item in items:
            key=item['image']
            assert key not in seen, 'Image leakage'; seen.add(key)
            image=read_image(key)
            label=tifffile.imread(item['label']).squeeze().astype(np.int32)
            assert image.shape[:2]==label.shape, (key,image.shape,label.shape)
            # Bound cached images to 1024 pixels per side; record original dimensions.
            h,w=label.shape; factor=min(1.,1024/max(h,w))
            if factor<1:
                size=(max(1,round(w*factor)),max(1,round(h*factor)))
                image=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
                label=cv2.resize(label,size,interpolation=cv2.INTER_NEAREST)
            dest=out/name; dest.mkdir(exist_ok=True)
            cache=dest/(item['id']+'.npz')
            np.savez_compressed(cache,image=(image*255).astype(np.uint8),label=label)
            item.update(cache=str(cache),original_shape=[h,w],scale=factor)
    manifest={'protocol':protocol,'seed':184,'splits':split}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(protocol, {k:len(v) for k,v in split.items()},flush=True)
    return manifest


def target_map(label):
    target=(label>0).astype(np.int64)
    target[find_boundaries(label,mode='inner') & (label>0)]=2
    return target


class Crops(torch.utils.data.Dataset):
    def __init__(self, items, size=128, length=1000):
        self.items=items; self.size=size; self.length=length
        self.cache=OrderedDict()
    def __len__(self): return self.length
    def __getitem__(self, i):
        item=random.choice(self.items)
        path=item['cache']
        if path not in self.cache:
            with np.load(path) as z: self.cache[path]=(z['image'],z['label'])
            if len(self.cache)>32: self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        image,label=self.cache[path]; s=self.size; h,w=label.shape
        if h<s or w<s:
            image=np.pad(image,((0,max(0,s-h)),(0,max(0,s-w)),(0,0)),mode='reflect')
            label=np.pad(label,((0,max(0,s-h)),(0,max(0,s-w))))
        y=random.randrange(image.shape[0]-s+1); x=random.randrange(image.shape[1]-s+1)
        image=image[y:y+s,x:x+s]; label=label[y:y+s,x:x+s]
        k=random.randrange(4); image=np.rot90(image,k); label=np.rot90(label,k)
        if random.random()<.5: image=image[:,::-1]; label=label[:,::-1]
        image=image.astype(np.float32)/255
        image=np.clip(image*random.uniform(.8,1.2)+random.uniform(-.05,.05),0,1)
        return torch.from_numpy(image.transpose(2,0,1).copy()),torch.from_numpy(target_map(label).copy())
