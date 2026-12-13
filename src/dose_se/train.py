from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from .config import seed_all
from .data import SpeechDataset, make_splits
from .models import build_model
from .diffusion import noise_levels, dose_loss

def train(cfg, data_root, out, device):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg.save(out/'config.json')
    seed_all(cfg.seed)
    train_pairs, val_pairs, test_pairs = make_splits(data_root, cfg)
    pd.DataFrame([(split, p[0].name) for split, pairs in [('train',train_pairs),('validation',val_pairs),('test',test_pairs)] for p in pairs], columns=['split','file']).to_csv(out/'split_manifest.csv',index=False)
    model = build_model(cfg,cfg.variant).to(device)
    levels = noise_levels(cfg,device)
    def loader(pairs, training):
        return DataLoader(SpeechDataset(pairs, training,cfg),batch_size=cfg.batch_size,shuffle=False,num_workers=cfg.num_workers,pin_memory=device.type=='cuda')
    train_loader, val_loader = loader(train_pairs,True),loader(val_pairs,False)
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg.learning_rate)
    @torch.no_grad()
    def validate():
        model.eval(); total=count=0
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.type=='cuda' else []):
            torch.manual_seed(cfg.seed)
            for clean,noisy in val_loader:
                total += dose_loss(model,cfg,clean.to(device),noisy.to(device),levels).item()*len(clean)
                count += len(clean)
        model.train()
        return total/count
    history=[]; best=float('inf'); running=count=0; batches=iter(train_loader)
    for step in tqdm(range(1,cfg.max_steps+1),desc='Training'):
        model.train()
        try: clean,noisy=next(batches)
        except StopIteration:
            batches=iter(train_loader); clean,noisy=next(batches)
        clean,noisy=clean.to(device),noisy.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss=dose_loss(model,cfg,clean,noisy,levels)
        if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss at {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1e9); optimizer.step()
        running += loss.item()*len(clean); count += len(clean)
        if step%cfg.validate_every==0 or step==cfg.max_steps:
            val=validate(); history.append(dict(step=step,train_loss=running/count,val_loss=val))
            if val<best:
                best=val; torch.save(model.state_dict(),out/'best_model.pt')
            pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
            tqdm.write(f'Step {step}: train={running/count:.5f}, validation={val:.5f}')
            running=count=0
    torch.save(model.state_dict(),out/'last_model.pt')
    return model
