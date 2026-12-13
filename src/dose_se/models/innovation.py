# Adapted from the supplied DOSE notebook; LMNT/DiffWave-derived portions
# Copyright 2020 LMNT, Inc. Apache-2.0; see LICENSES and NOTICE.md.
from math import sqrt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def Conv1d(*args, **kwargs):
    layer = nn.Conv1d(*args, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    return layer

class NoiseStatistics(nn.Module):
    def __init__(self, schedule):
        super().__init__()
        self.register_buffer('alpha_bar', torch.tensor(np.cumprod(1-np.asarray(schedule)), dtype=torch.float32))

    def forward(self,t,noisy,dropped=None):
        a=self.alpha_bar[t.long().reshape(-1)].clamp(1e-6,1-1e-6)
        dropped=torch.zeros_like(a,dtype=torch.bool) if dropped is None else dropped.reshape(-1).bool()
        y=noisy.float()
        frame=min(320,y.shape[-1])
        power=y.unfold(-1,frame,frame).square().mean(-1)
        R=torch.quantile(power,0.2,dim=-1).clamp_min(1e-8)
        P=torch.where(dropped,1/a+y.square().mean(-1),(1-a)/a)
        return P.log().clamp(-12,12)[:,None], R.log().clamp(-12,12)[:,None]

class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation, innovation, gain_cap=0.25, gain_init_bias=-2.0):
        super().__init__()
        self.dilated_conv=Conv1d(channels,2*channels,3,padding=dilation,dilation=dilation)
        self.output_projection=Conv1d(channels,2*channels,1)
        self.gain_bias=nn.Parameter(torch.full((channels,),gain_init_bias))
        self.diffusion_slope=nn.Parameter(torch.full((channels,),-2.0))
        self.observation_slope=nn.Parameter(torch.full((channels,),-2.0))
        self.bias=nn.Parameter(torch.zeros(channels))
        self.innovation=innovation
        self.gain_cap = gain_cap
        self.collect_gain=False
        self.last_gain=None
        self.last_relative_correction=None

    def forward(self,x,logP,observation,logR):
        logits=self.gain_bias+F.softplus(self.diffusion_slope)*logP-F.softplus(self.observation_slope)*logR
        K=(self.gain_cap*torch.sigmoid(logits)).unsqueeze(-1)
        # Original residual path x is preserved; only convolution input is modulated.
        correction=K*(observation-x) if self.innovation else -K*x
        h=x+correction+self.bias[None,:,None]
        if self.collect_gain:
            self.last_gain=K.detach().mean(dim=(0,2)).cpu()
            self.last_relative_correction=(correction.detach().square().mean().sqrt()/(x.detach().square().mean().sqrt()+1e-8)).item()
        z=self.dilated_conv(h)
        gate,filt=z.chunk(2,dim=1)
        residual,skip=self.output_projection(torch.sigmoid(gate)*torch.tanh(filt)).chunk(2,dim=1)
        return (x+residual)/sqrt(2.0),skip

class CompressConcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2,1,1)
    def forward(self,x,x_init):
        return self.conv(torch.cat([x,x_init],dim=1))


class DOSE(nn.Module):
    def __init__(self, params, innovation=True):
        super().__init__()
        self.params = params
        C = params.residual_channels
        self.input_projection = Conv1d(1,C,1)  # legacy unused, retained for count
        self.version46_input_projection = Conv1d(2,C,1)
        self.compress_concat = CompressConcat() # legacy unused
        self.noise_statistics = NoiseStatistics(params.noise_schedule)
        self.residual_layers = nn.ModuleList([ResidualBlock(C,2**(i%params.dilation_cycle_length),innovation,params.gain_cap,params.gain_init_bias) for i in range(params.residual_layers)])
        self.skip_projection = Conv1d(C,C,1)
        self.output_projection = Conv1d(C,1,1)
        nn.init.zeros_(self.output_projection.weight)

    def forward(self,audio,diffusion_step,spectrogram,dropped=None):
        logP,logR = self.noise_statistics(diffusion_step,spectrogram,dropped)
        y = spectrogram.unsqueeze(1)
        observation = F.relu(F.conv1d(y,self.version46_input_projection.weight[:,1:2,:],bias=None))
        x = F.relu(self.version46_input_projection(torch.cat([audio.unsqueeze(1),y],dim=1)))
        skip = None
        for layer in self.residual_layers:
            x,s = layer(x,logP,observation,logR)
            skip = s if skip is None else skip+s
        return self.output_projection(F.relu(self.skip_projection(skip/sqrt(len(self.residual_layers)))))

