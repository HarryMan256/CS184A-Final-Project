"""Generate a report exclusively from measured JSON outputs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=Path('results')
    result=json.loads((out/'summary.json').read_text())
    config=json.loads((out/'config.json').read_text())
    history=json.loads((out/'history.json').read_text())
    baseline=json.loads((out/'baseline_metrics.json').read_text()) if (out/'baseline_metrics.json').exists() else None
    ours=json.loads((out/'test_metrics.json').read_text())
    lines=['# GE-ViT + FPN microscopy segmentation results','',
           f"On the 101-image tuning evaluation, the trained model achieved foreground IoU {result['test']['foreground_iou']:.4f} and instance F1 {result['test']['instance_f1_05']:.4f}. These are measured subset results, not a full hidden-test challenge score.",
           f"GPU: {config['gpu']}. Seed: 184. Parameters: {config['parameters']:,}. Completed epochs: {len(history)}.",
           f"Training and evaluation elapsed: {result['elapsed_minutes']:.1f} minutes (download/preprocessing excluded).",'',
           '## Experiment protocol','',result['protocol'],'',
           'The official tuning set is the final evaluation set after checkpoint selection on an internal training holdout. No claim is made about the separate 422-image challenge test set.',
           'For timely feedback, checkpoint selection uses the first 20 internal validation images. Final validation evaluation uses the entire internal holdout. Instance matching uses a sparse maximum-cardinality bipartite graph to handle dense cell images.',
           'Images are independently normalized and resized to at most 1024 pixels per side. All comparison scores use that resolution. Instance F1 uses one-to-one matching at IoU >= 0.5, excluding objects intersecting a two-pixel image boundary. Scores are macro averages across images.','',
           '| Method | Foreground IoU | Instance F1 @ IoU 0.5 | Images |',
           '|---|---:|---:|---:|',
           f"| GE-ViT + FPN (ours) | {result['test']['foreground_iou']:.4f} | {result['test']['instance_f1_05']:.4f} | {result['test']['n_images']} |"]
    if 'postprocessing_selection' in result:
        fixed=json.loads((out/'fixed_test_metrics.json').read_text())['summary']
        lines.append(f"| Same model, default postprocessing | {fixed['foreground_iou']:.4f} | {fixed['instance_f1_05']:.4f} | {fixed['n_images']} |")
    if baseline:
        b=baseline['summary']
        lines.append(f"| Released official baseline masks | {b['foreground_iou']:.4f} | {b['instance_f1_05']:.4f} | {b['n_images']} |")
        matched={r['id']:r for r in baseline['per_image']}
        assert set(matched)=={r['id'] for r in ours['per_image']}, 'Baseline/image mismatch'
        rng=np.random.default_rng(184)
        lines+=['','## Paired comparison','']
        for name,label in [('foreground_iou','Foreground IoU'),('instance_f1_05','Instance F1')]:
            delta=np.array([r[name]-matched[r['id']][name] for r in ours['per_image']])
            boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            low,high=np.quantile(boot,[.025,.975])
            lines.append(f'{label} difference (ours minus baseline): {delta.mean():+.4f}; paired image bootstrap 95% interval [{low:+.4f}, {high:+.4f}].')
        lines+=['',baseline['note'],f"Baseline source: {baseline['source']}"]
        fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(2); width=.35
        ax.bar(x-width/2,[result['test'][k] for k in ['foreground_iou','instance_f1_05']],width,label='GE-ViT + FPN')
        ax.bar(x+width/2,[b[k] for k in ['foreground_iou','instance_f1_05']],width,label='Released baseline')
        ax.set_xticks(x,['Foreground IoU','Instance F1 @ 0.5']); ax.set_ylim(0,1); ax.legend(); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    if 'postprocessing_selection' in result:
        selection=result['postprocessing_selection']; chosen=selection['selected']
        lines+=['','## Postprocessing selection','',
                f"A prespecified 36-setting grid selected foreground threshold {chosen['foreground']}, interior threshold {chosen['interior']}, and minimum object size {chosen['min_size']} on the first {len(selection['selection_ids'])} internal validation images, maximizing mean instance F1. Network weights were unchanged. Default results are retained above and in fixed_* JSON files.",
                f"Calibration and repeated evaluation took an additional {result['calibration_elapsed_minutes']:.1f} minutes."]
    if (out/'public_test_metrics.json').exists():
        public=json.loads((out/'public_test_metrics.json').read_text())
        lines+=['','## Independent public test subset','',public['protocol'],'',
                '| Method | Foreground IoU | Instance F1 @ IoU 0.5 | Images |','|---|---:|---:|---:|']
        for key,label in [('ours','GE-ViT + FPN'),('released_winner','Released winning method masks')]:
            scores=public[key]
            lines.append(f"| {label} | {scores['foreground_iou']:.4f} | {scores['instance_f1_05']:.4f} | {scores['n_images']} |")
        lines+=['',public['reference'],f"Source: {public['source']}"]
    lines+=['','## Architecture and limitations','',
            'The backbone adapts official GE-ViT lifting and group local attention (Xu et al., UAI 2023). Three residual group attention stages (24/48/72 channels), two heads and 3x3 neighborhoods feed a pointwise group FPN. Group averaging produces background/interior/boundary logits, followed by marker watershed.',
            'This run uses p4m/D4: four right-angle rotations and reflections. It does not demonstrate exact continuous E(2) equivariance. Pooling restricts translation equivariance to the sampling lattice. Adam minimizes soft foreground Jaccard plus weighted three-class cross entropy. The model was trained from scratch under a short compute budget, so results do not measure convergence or establish superiority of an equivariant architecture.',
            'The released baseline uses prior training and its published masks, with no extra model training or inference here. Its training budget and exact architecture are not controlled. Baseline inference used its original source resolution before masks were resized for scoring.',
            '', 'Paper: https://proceedings.mlr.press/v216/xu23b.html',
            'Official GE-ViT code: https://github.com/ZJUCDSYangKaifan/GEVit',
            'Dataset: https://zenodo.org/records/10719375','',
            '## Outputs','',
            '`best.pt` is selected using validation foreground IoU. `last.pt` also preserves optimizer/scaler state. Config, history, split manifest, per-image metrics, curves and examples provide the reproducibility record.']
    lines+=['','## Figures','','![Training curves](training_curves.png)','','![Tuning comparison](comparison.png)']
    if (out/'public_test_comparison.png').exists():
        lines+=['','![Public test comparison](public_test_comparison.png)','','![Public test example](public_test_example_00.png)']
    else:
        lines+=['','![Tuning example](test_example_00.png)']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print((out/'REPORT.md').read_text(),flush=True)


if __name__=='__main__': main()
