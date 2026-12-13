from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def audio_folder(root, *names):
    matches = [p for name in names for p in Path(root).rglob(name)
               if p.is_dir() and next(p.glob('*.wav'), None) is not None]
    if len(matches) != 1:
        raise ValueError(f'Expected one folder for {names}; found {matches}')
    return matches[0]

def paired_files(clean_dir, noisy_dir):
    clean = {p.name: p for p in clean_dir.glob('*.wav')}
    noisy = {p.name: p for p in noisy_dir.glob('*.wav')}
    assert clean.keys() == noisy.keys(), 'Clean and noisy filenames must match.'
    return [(clean[name], noisy[name]) for name in sorted(clean)]

def make_splits(root, cfg):
    train_pairs = paired_files(audio_folder(root, 'clean_trainset_28spk_wav', 'clean_trainset_wav'),
                               audio_folder(root, 'noisy_trainset_28spk_wav', 'noisy_trainset_wav'))
    test_pairs = paired_files(audio_folder(root, 'clean_testset_wav'), audio_folder(root, 'noisy_testset_wav'))
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(train_pairs)
    rng.shuffle(test_pairs)
    val_pairs, train_pairs = train_pairs[:cfg.val_data], train_pairs[cfg.val_data:][:cfg.train_data]
    test_pairs = test_pairs[:cfg.test_data]
    if not all((train_pairs, val_pairs, test_pairs)) or len(val_pairs) != cfg.val_data or (cfg.train_data is not None and len(train_pairs) != cfg.train_data):
        raise ValueError('Invalid split sizes; reduce train_data or val_data.')
    return train_pairs, val_pairs, test_pairs

def load_pair(pair, sample_rate=16000):
    import librosa
    clean = librosa.load(pair[0], sr=sample_rate, mono=True)[0]
    noisy = librosa.load(pair[1], sr=sample_rate, mono=True)[0]
    if clean.shape != noisy.shape:
        raise ValueError(f'Audio lengths differ: {pair[0].name}')
    return clean, noisy

class SpeechDataset(Dataset):
    def __init__(self, pairs, training, cfg):
        self.pairs, self.training, self.cfg = pairs, training, cfg
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, index):
        clean, noisy = load_pair(self.pairs[index], self.cfg.sample_rate)
        length = self.cfg.audio_len
        padding = max(0, length - len(clean))
        clean, noisy = np.pad(clean, (0, padding)), np.pad(noisy, (0, padding))
        extra = len(clean) - length
        start = random.randint(0, extra) if self.training else extra // 2
        return torch.from_numpy(clean[start:start+length]), torch.from_numpy(noisy[start:start+length])
