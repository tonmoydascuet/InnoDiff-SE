import argparse
from pathlib import Path
import torch
from .config import Config, seed_all

def main():
    parser=argparse.ArgumentParser(description='DOSE speech enhancement research experiments')
    parser.add_argument('command',choices=['train','evaluate','enhance','count'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--out')
    parser.add_argument('--checkpoint')
    parser.add_argument('--input')
    parser.add_argument('--device',default='auto')
    args=parser.parse_args(); cfg=Config.load(args.config)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    def require(*names):
        for name in names:
            if not getattr(args,name): parser.error('--'+name.replace('_','-')+' is required')
    if args.command=='count':
        from .models import build_model
        print(f'{cfg.variant}: {sum(p.numel() for p in build_model(cfg,cfg.variant).parameters()):,} registered parameters')
    elif args.command=='train':
        require('data_root','out')
        from .train import train
        train(cfg,args.data_root,args.out,device)
    elif args.command=='evaluate':
        require('data_root','checkpoint','out')
        from .evaluate import evaluate
        evaluate(cfg,args.data_root,args.checkpoint,args.out,device)
    else:
        require('input','checkpoint','out')
        import librosa
        import soundfile as sf
        from .evaluate import load_model
        from .diffusion import enhance_stages
        seed_all(cfg.seed)
        noisy=librosa.load(args.input,sr=cfg.sample_rate,mono=True)[0]
        if not len(noisy): raise ValueError('Empty input')
        _,final=enhance_stages(load_model(cfg,args.checkpoint,device),cfg,noisy,device)
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        sf.write(args.out,final,cfg.sample_rate,subtype='FLOAT')

if __name__=='__main__': main()
