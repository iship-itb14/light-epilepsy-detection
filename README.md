# Listening for Seizures

Lightweight epilepsy detection from EEG, a Neural Networks final project at the University of Colorado Boulder (Fall 2026).

Website: https://iship-itb14.github.io/light-epilepsy-detection/

Team: Sejal Hukare, Ishita Pawar, Swejal Gabhane.

## Editing the site
Teammates: read [CONTRIBUTING.md](CONTRIBUTING.md) before your first edit. It covers running the site locally, the branch workflow, how to add a page, and the design rules.

Quick start: `python3 -m http.server 8000`, then open http://localhost:8000

## Sources
- World Health Organization, Epilepsy fact sheet (2024)
- Natural Earth land outlines via world-atlas

## Licence
Our own code, text and figures are released under the MIT License (see [LICENSE](LICENSE)). Some things in this repository, or used by it, are not ours and keep their own terms:

- **CHB-MIT Scalp EEG Database** (PhysioNet, https://physionet.org/content/chbmit/1.0.0/), Open Data Commons Attribution License v1.0. The repository holds its summary files, checksums and a few short EEG excerpts for the website figures and live demo. If you use the data, cite:
  - Guttag, J. (2010). *CHB-MIT Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
  - Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD thesis, Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/54669
  - Pollard, T., et al. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z
- **Siena Scalp EEG Database** (PhysioNet, https://physionet.org/content/siena-scalp-eeg/1.0.0/), Creative Commons Attribution 4.0. Only our results are stored here, not the recordings. If you use the data, cite:
  - Detti, P. (2020). *Siena Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060
  - Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020). EEG synchronization analysis for seizure prediction: A study on data of noninvasive recordings. *Processes*, 8(7), 846. https://doi.org/10.3390/pr8070846
  - Pollard et al. (2026), as above.
- **Bonn EEG data** (University of Bonn), used only in the leakage demo. It is not stored here; `code/07_get_bonn.sh` downloads it. Cite Andrzejak, R. G., et al. (2001), *Physical Review E*, 64, 061907.
- **Photographs** in `assets/img/stock/` are from Pexels and are used under the [Pexels licence](https://www.pexels.com/license/). They are not covered by the MIT License. Photographers are named in each caption.
- **Map outlines** come from Natural Earth (public domain) via world-atlas (ISC License).

## Not a medical device
This is a student research and teaching project. It has not been clinically tested or approved, and it must not be used to diagnose, monitor or treat anyone.
