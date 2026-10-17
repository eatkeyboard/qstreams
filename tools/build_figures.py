"""Regenerate publication figures/tables from the included, already measured scalars."""
from pathlib import Path
import argparse, json, sys, shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('Choose a new directory')
    a.out.mkdir(parents=True)
    import matplotlib.pyplot as plt
    import build_evidence as v3
    import mechanism_figures
    d=json.loads((ROOT/'results/paper-data.json').read_text())
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    v3.architecture(a.out);v3.paired(d,a.out);v3.readout_figure(d,a.out);v3.cost(d,a.out);v3.sd1_figure(d,a.out)
    mechanism_figures.effect_figures(d,a.out);mechanism_figures.supplemental(d,a.out);v3.tables(d,a.out)
    import sd1_figures
    sd1_figures.render(d['sd1'],a.out/'sd1')
    for name in ['native-directions','native-directions-seeds','dose-response','layer-ablation','joint-nonlinearity','native-geometry']:
        for ext in ['pdf','png']:shutil.copyfile(a.out/'sd1'/f'{name}.{ext}',a.out/f'sd1-{name}.{ext}')
    print(json.dumps({'status':'built','figures':16,'source':'included saved scalar records','GPU_executed':False}))
