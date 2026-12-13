# Dataset setup
Obtain the [VoiceBank–DEMAND paired noisy/clean corpus](https://datashare.ed.ac.uk/handle/10283/2791) under its applicable terms. Extract the four directories under `data/`:

```
data/
  clean_trainset_28spk_wav/
  noisy_trainset_28spk_wav/
  clean_testset_wav/
  noisy_testset_wav/
```
Files are paired by identical filename, sorted, shuffled with NumPy default_rng(42), then split into 1,000 validation and 5,000 training pairs. All 824 test utterances are used. A random utterance validation split is **not** speaker disjoint. No audio or model weights are distributed here. Notebook audio playback outputs have been removed for redistribution caution; original plot and text evidence remain.
