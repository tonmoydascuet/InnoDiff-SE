import numpy as np
import pytest
import torch
from dose_se.config import Config
from dose_se.models import build_model
from dose_se.diffusion import noise_levels,dose_loss,enhance_stages

torch.set_num_threads(1)
@pytest.mark.parametrize('variant,expected',[('baseline',2308932),('innovation',1002948),('statistics_only',1002948)])
def test_parameter_counts(variant,expected):
    cfg=Config(variant=variant)
    assert sum(p.numel() for p in build_model(cfg,variant).parameters())==expected

@pytest.mark.parametrize('variant',['baseline','innovation','statistics_only'])
def test_forward_backward_and_sampler(variant):
    cfg=Config(variant=variant,residual_layers=3,residual_channels=8)
    model=build_model(cfg,variant)
    x=torch.randn(2,128)*.05; y=x+torch.randn_like(x)*.03
    with torch.no_grad(): model.output_projection.weight.normal_(0,.01)
    loss=dose_loss(model,cfg,x,y,noise_levels(cfg,'cpu'))
    loss.backward(); assert torch.isfinite(loss)
    if variant!='baseline':
        for name in ['gain_bias','diffusion_slope','observation_slope','bias']:
            g=getattr(model.residual_layers[0],name).grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0
    for length in [73,513]:
        a,b=enhance_stages(model,cfg,np.random.randn(length).astype('float32')*.03,'cpu')
        assert a.shape==b.shape==(length,) and np.isfinite(b).all()


def test_conditioning_accounting():
    from dose_se.parameter_audit import audit
    b = audit(Config(variant='baseline'))
    v = audit(Config(variant='innovation'))
    assert b['conditioning_total'] == 1313664
    assert v['conditioning_total'] == 7680
    assert b['nonconditioning_total'] == v['nonconditioning_total'] == 995268
    assert b['unused_legacy'] == v['unused_legacy'] == 131
    assert b['conditioning_total']/v['conditioning_total'] == pytest.approx(171.05)


def test_gain_bounds_and_monotonicity():
    from dose_se.models.innovation import ResidualBlock
    import torch.nn.functional as F
    b = ResidualBlock(8, 1, True)
    def gain(p, r):
        return b.gain_cap * torch.sigmoid(b.gain_bias + F.softplus(b.diffusion_slope)*p - F.softplus(b.observation_slope)*r)
    g = gain(0., 0.)
    assert torch.all((g > 0) & (g < b.gain_cap))
    assert torch.all(gain(1., 0.) > g)
    assert torch.all(gain(0., 1.) < g)
