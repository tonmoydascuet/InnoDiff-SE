from dataclasses import dataclass, asdict
from pathlib import Path
import json
import random
import numpy as np
import torch

@dataclass
class Config:
    variant: str = "innovation"
    max_steps: int = 50000
    train_data: int | None = 5000
    val_data: int = 1000
    test_data: int | None = None
    batch_size: int = 2
    learning_rate: float = 2e-4
    validate_every: int = 500
    num_workers: int = 2
    seed: int = 42
    sample_rate: int = 16000
    audio_len: int = 32000
    n_mels: int = 80
    residual_channels: int = 64
    residual_layers: int = 30
    dilation_cycle_length: int = 10
    unconditional: bool = True
    dropout_rate: float = 0.5
    step1: int = 35
    step2: int = 15
    gain_cap: float = 0.25
    gain_init_bias: float = -2.0

    @property
    def noise_schedule(self):
        return np.linspace(1e-4, 0.035, 50).tolist()

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
