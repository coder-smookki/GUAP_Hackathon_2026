# NeuroArt hackathon solution (GUAP, 19 December 2026)

Code for the six tasks of the hackathon "NeuroArt: мозговая активность и Art-Science":
EEG-driven video (1.1) and sound (1.2), functional state classification (2.1),
attention index forecasting (2.2), person identification and archive search (3.1),
and synthetic EEG with an autonomous installation video (3.2).

The organizer data are not part of this repository. Point the commands at the
unpacked module folders `01_Visual_Audio`, `02_Analytics` and `03_Archive_Synthesis`.

## Requirements

- Python 3.12 with the pinned packages from `requirements.txt` (the organizer versions).
- FFmpeg with libx264 and the native AAC encoder. Sync checks were made with FFmpeg 9.0.2;
  set `NEUROART_FFMPEG` to choose a binary, otherwise `/opt/homebrew/bin/ffmpeg`, `PATH`
  and the imageio-ffmpeg binary are tried in that order.
- No network access is needed.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Commands

Every task has a validation mode (default) that never reads test signals, and a final
mode that performs the single guarded build of the submission files.

```
M1=/path/to/01_Visual_Audio
M2=/path/to/02_Analytics
M3=/path/to/03_Archive_Synthesis
OUT=/path/outside/the/repository

python -m neuroart m1  --module-dir $M1 --out $OUT
python -m neuroart m21 --module-dir $M2 --out $OUT
python -m neuroart m22 --module-dir $M2 --out $OUT
python -m neuroart m31 --module-dir $M3 --out $OUT
python -m neuroart m32 --module-dir $M3 --out $OUT
python -m neuroart dream --module-dir $M3 --out $OUT
python -m neuroart all --m1 $M1 --m2 $M2 --m3 $M3 --out $OUT

python -m neuroart m21 --module-dir $M2 --out $OUT --final
python -m neuroart check --m1 $M1 --m2 $M2 --m3 $M3 --out $OUT
python -m unittest discover -s tests
```

`all --final` builds 2.1, 2.2, 3.1, 3.2 and the dream video; the module 1 final build is
run separately with `m1 --final`.

## Output layout

```
$OUT/validation/<task>/   metrics, figures and validation renders
$OUT/models/<task>/       fitted pipelines (joblib) and parameter files (JSON)
$OUT/submission/          files in the organizer formats
$OUT/manifests/<task>.json  final-run record: time, outputs with SHA256, test signals read, versions
$OUT/test_access.jsonl    every final-run attempt
$OUT/summaries/           per-run summaries with package versions
```

## Data handling rules in the code

- `neuroart.data.ModuleData` checks sampling rate, units, dtype, finiteness and the
  channel order of each table (10-20 names for art, history and archive; HBN names for
  states) and raises `TestLockedError` for any test signal outside a final run.
- `neuroart.guard.FinalRun` refuses to start when the outputs or the manifest already
  exist, so a final build cannot be repeated or overwritten silently.
- Models are trained on train only; validation is used for choices and evaluation.
  Cross-validation holds out whole people; all trainable transforms are refit inside each split.
- The organizer `common.py` is loaded by path under a module-specific name
  (`neuroart.organizer.load_common`), so the copies in modules 2 and 3 and `starter.py`
  never shadow each other.
- Fixed seed `neuroart.SEED = 20261219`.

## Data sources and licences

- art, history, archive: Yulin Wang, Wei Duan, Lihong Ding, Debo Dong, Xu Lei.
  A test-retest resting and cognitive state EEG dataset. OpenNeuro ds004148 v1.0.0,
  https://doi.org/10.18112/openneuro.ds004148.v1.0.0 and https://doi.org/10.1038/s41597-022-01607-9.
  Licence CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/.
- states: Healthy Brain Network (HBN) EEG Release 3, Child Mind Institute. Seyed Yahya Shirazi,
  Alexandre Franco, Mauricio Scopel Hoffmann, Nathalia B. Esper, Dung Truong, Arnaud Delorme,
  Michael Milham, Scott Makeig. https://doi.org/10.18112/openneuro.ds005507.v1.0.1,
  https://doi.org/10.1101/2024.10.03.615261, https://doi.org/10.1038/sdata.2017.181.
  Licence CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/. Synthetic windows
  produced by task 3.2 are adaptations of these data and are distributed, if at all, under
  the same licence with this attribution.
- Changes made by the organizers to both datasets: channel and time selection, filtering,
  downsampling to 125 Hz, amplitude limiting, pseudonymisation and conversion. The authors of
  the source datasets are not responsible for the tasks or results. The code uses only the
  pseudonymous codes and does not attempt to identify anyone.

## Methods credited

- Multivariate phase-randomised surrogates: D. Prichard and J. Theiler, Phys. Rev. Lett. 73, 951 (1994),
  https://doi.org/10.1103/PhysRevLett.73.951. The same idea is used by `ft_surrogate` in
  braindecode (BSD-3-Clause); no braindecode code is included.
- Tangent-space features of channel covariances follow the approach of the pyRiemann project
  (BSD-3-Clause); implemented here with SciPy, no pyRiemann code is included.
