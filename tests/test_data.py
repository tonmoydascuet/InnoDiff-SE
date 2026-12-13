from dose_se.config import Config
from dose_se.data import make_splits

def test_fixed_split(tmp_path):
    for folder in ['clean_trainset_28spk_wav','noisy_trainset_28spk_wav','clean_testset_wav','noisy_testset_wav']:
        path=tmp_path/folder;path.mkdir()
        for i in range(10 if 'train' in folder else 4):
            (path/f'{i}.wav').touch()
    cfg=Config(train_data=5,val_data=2,test_data=None)
    a=make_splits(tmp_path,cfg);b=make_splits(tmp_path,cfg)
    assert a==b and tuple(map(len,a))==(5,2,4)
    assert set(a[0]).isdisjoint(a[1])
