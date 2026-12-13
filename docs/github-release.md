# GitHub release guide

Suggested repository: `dose-innovation-se` (descriptive working name; change if desired). The repository is prepared for publication, but not uploaded automatically.

1. Confirm authorship and upstream redistribution permission as explained in NOTICE.md. Begin with a **private** GitHub repository until cleared. Review figures for dataset-identifying details and remove any material you lack rights to share.
2. Create a new empty repository on GitHub without auto-generating a README. Unzip this archive and open a terminal inside `DOSE-Innovation-SE/`.
3. Run:

```bash
git init
git add .
git commit -m "Initial research repository: DOSE V2.7 experiments"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/dose-innovation-se.git
git push -u origin main
```

Suggested description: `Innovation-guided diffusion speech enhancement | 171× conditioning compression, 56.56% fewer overall parameters | PyTorch`.

Suggested topics: `speech-enhancement`, `audio-signal-processing`, `diffusion-models`, `pytorch`, `model-compression`, `voicebank-demand`, `reproducible-research`.

Review README claims and CITATION.cff authors before sharing. No external release or peer-reviewed acceptance is asserted. Do not attach dataset audio or model weights without rights and provenance checks.
