from pathlib import Path
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from tqdm.auto import tqdm
from .config import seed_all
from .data import make_splits, load_pair
from .models import build_model
from .diffusion import enhance_stages

def load_model(cfg, checkpoint, device):
    model=build_model(cfg,cfg.variant).to(device)
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    return model.eval()

def evaluate(cfg,data_root,checkpoint,out,device):
    from .metrics import composite, METRICS, sisdr
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    model=load_model(cfg,checkpoint,device)
    seed_all(cfg.seed)
    _,_,pairs=make_splits(data_root,cfg)
    rows=[]
    for i,pair in enumerate(tqdm(pairs,desc='Testing')):
        clean,noisy=load_pair(pair,cfg.sample_rate)
        first,final=enhance_stages(model,cfg,noisy,device)
        row={'file':pair[0].name}
        for label,w in [('Noisy',noisy),('Pass1',first),('DOSE',final)]:
            row.update({f'{label}_{m}':v for m,v in zip(METRICS,composite(clean,w,cfg.sample_rate))})
            row[f'{label}_SI_SDR']=sisdr(clean,w)
        row['input_snr_db']=10*np.log10((np.sum(clean.astype(np.float64)**2)+1e-12)/(np.sum((noisy-clean).astype(np.float64)**2)+1e-12))
        row['waveform_l1']=np.mean(np.abs(final-clean)); rows.append(row)
        if i==0:
            for label,w in [('clean',clean),('noisy',noisy),('pass1',first),('enhanced',final)]:
                sf.write(out/f'example_{label}.wav',w,cfg.sample_rate,subtype='FLOAT')
    scores=pd.DataFrame(rows); scores.to_csv(out/'test_metrics.csv',index=False)
    summary=[]
    for m in [*METRICS,'SI_SDR']:
        a,b=scores[f'Noisy_{m}'],scores[f'DOSE_{m}']; valid=np.isfinite(a)&np.isfinite(b)
        summary.append(dict(metric=m,noisy=a[valid].mean(),enhanced=b[valid].mean(),change=(b[valid]-a[valid]).mean(),pairs=int(valid.sum())))
    table=pd.DataFrame(summary); table.to_csv(out/'metric_summary.csv',index=False); print(table.to_string(index=False))
    return table
