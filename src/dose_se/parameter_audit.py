"""Exact registered-parameter accounting; no checkpoints or dataset required."""
from .models import build_model


def audit(cfg):
    model = build_model(cfg, cfg.variant)
    groups = {'embedding_128_to_512': 0, 'embedding_512_to_512': 0,
              'block_dense_projection': 0, 'gain_bias': 0,
              'diffusion_slope': 0, 'observation_slope': 0,
              'feature_bias': 0, 'other_layers': 0, 'unused_legacy': 0}
    for name, p in model.named_parameters():
        if name.startswith('diffusion_embedding.projection1.'):
            key = 'embedding_128_to_512'
        elif name.startswith('diffusion_embedding.projection2.'):
            key = 'embedding_512_to_512'
        elif '.diffusion_projection.' in name:
            key = 'block_dense_projection'
        elif name.startswith('residual_layers.') and len(name.split('.')) == 3 and name.split('.')[-1] in ('gain_bias', 'diffusion_slope', 'observation_slope', 'bias'):
            key = 'feature_bias' if name.endswith('.bias') else name.split('.')[-1]
        elif name.startswith(('input_projection.', 'compress_concat.')):
            key = 'unused_legacy'
        else:
            key = 'other_layers'
        groups[key] += p.numel()
    conditioning = sum(v for k, v in groups.items() if k not in ('other_layers', 'unused_legacy'))
    total = sum(groups.values())
    assert total == sum(p.numel() for p in model.parameters())
    return {**groups, 'conditioning_total': conditioning,
            'nonconditioning_total': groups['other_layers'] + groups['unused_legacy'],
            'registered_total': total, 'forward_used_total': total - groups['unused_legacy']}
