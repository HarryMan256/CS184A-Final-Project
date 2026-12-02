"""Bundle measured results, checkpoints and runnable source for download."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default='184A_cellseg_results.zip'); args=parser.parse_args()
    root=Path.cwd(); paths=[]
    for path in (root/'results').rglob('*'):
        if not path.is_file() or path.name=='EXPORT_MANIFEST.json': continue
        sample=re.search(r'_example_(\d+)\.png$',path.name)
        if sample and int(sample.group(1))>=2: continue
        paths.append(path)
    paths+=list(root.glob('*.py'))+list(root.glob('*.log'))
    for name in ['README.md','requirements.txt','Reproduce_GEViT_CellSeg.ipynb']:
        if (root/name).exists(): paths.append(root/name)
    paths+=list((root/'vendor/GEVit/g_selfatt').rglob('*.py'))
    paths.append(root/'vendor/GEVit/LICENSE')
    records=[]
    for path in paths:
        records.append({'path':path.relative_to(root).as_posix(),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest={'files':records,'examples':'Two qualitative examples per evaluation partition are included; full generated examples remain in the Colab results folder.','dataset_download':'Raw datasets are excluded; use the self-contained reproduction notebook and verified official downloads.'}
    (root/'results/EXPORT_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    target=Path(args.output)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in paths: archive.write(path,path.relative_to(root))
        archive.write(root/'results/EXPORT_MANIFEST.json','results/EXPORT_MANIFEST.json')
    print(json.dumps({'output':str(target.resolve()),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'files':len(records)+1}),flush=True)


if __name__=='__main__': main()
