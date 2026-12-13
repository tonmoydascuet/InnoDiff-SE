import numpy as np
import torch
import torch.nn.functional as F

def noise_levels(cfg, device):
    return torch.tensor(np.cumprod(1 - np.asarray(cfg.noise_schedule)), dtype=torch.float32, device=device)

def predict(model, cfg, audio, t, noisy, dropped=None):
    if cfg.variant == 'baseline':
        return model(audio, t, noisy)
    return model(audio, t, noisy, dropped=dropped)

def dose_loss(model, cfg, clean, noisy, levels):
    audio = clean.clone()
    t = torch.randint(len(cfg.noise_schedule), (len(clean),), device=clean.device)
    scale = levels[t].unsqueeze(1)
    noise = torch.randn_like(audio)
    masks = torch.bernoulli(torch.zeros(len(clean)) + cfg.dropout_rate)
    for i in range(len(clean)):
        if masks[i] == 1:
            audio[i] = torch.randn_like(audio[i])
    audio = scale.sqrt() * audio + (1-scale).sqrt() * noise
    return F.l1_loss(predict(model, cfg, audio, t, noisy, masks.to(clean.device).bool()).squeeze(1), clean)

@torch.no_grad()
def enhance_stages(model, cfg, noisy, device):
    model.eval()
    levels = noise_levels(cfg, device)
    condition = torch.as_tensor(noisy, dtype=torch.float32, device=device).unsqueeze(0)
    def run(prior, t):
        a = levels[t]
        audio = a.sqrt()*prior + (1-a).sqrt()*torch.randn_like(condition)
        return predict(model, cfg, audio, torch.tensor([t], device=device), condition).clamp(-1,1).squeeze(1).float()
    first = run(condition, cfg.step1)
    final = run(0.5*(first+condition), cfg.step2)
    return first[0].cpu().numpy(), final[0].cpu().numpy()
