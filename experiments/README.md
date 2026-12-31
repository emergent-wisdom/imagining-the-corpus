# Reproducing Imagining the Corpus

These are the small experiments in Sections 3 and 7.1 and Appendices B and C of
[the December 31 preprint](../imagining-the-corpus.pdf). The exercises, images
and answers are generated locally. No text collection, videos, external model,
GPU, API key or network connection is needed to run them once the dependencies
are installed.

The proposed whole-document compiler, corpus-wide training and Reader-guided
choice of shots remain research proposals. The experiments here use small
recurrent learners, generated exercises and known histories.

## 1. Check the paper in seconds

Start in the directory containing `imagining-the-corpus.tex`. These commands
use a new Python 3.12 environment. The first two checks need only NumPy.

```sh
python3.12 -m venv ../itc-env
. ../itc-env/bin/activate
python -m pip install numpy==2.5.2
python experiments/check.py
```

This recalculates the means and paired intervals in Tables 1–15 and the box
study means in Table 16 from the [two result files](../results/README.md).
It compares 621 numbers to the LaTeX source. It also recomputes the two
20,000-draw bootstrap intervals in Appendix C.

## 2. Score the saved outputs without training

Download [imagining-the-corpus-predictions.zip](https://github.com/emergent-wisdom/imagining-the-corpus/releases/download/v5/imagining-the-corpus-predictions.zip)
from the [version 5 release](https://github.com/emergent-wisdom/imagining-the-corpus/releases/tag/v5)
or the [Zenodo record](https://doi.org/10.5281/zenodo.22104891).
Save the file next to the repository directory. The file is 400,187,073 bytes.
Its SHA-256 is `90b391447fa309677c13965b4f63d9753ccc7c71bd9df9b6945f2cf363e4e52d`.

```sh
python -m zipfile -e ../imagining-the-corpus-predictions.zip ../itc-data
python experiments/compare.py ../itc-data/imagining-the-corpus-predictions
python experiments/score.py ../itc-data/imagining-the-corpus-predictions --save ../itc-rebuilt
```

`compare.py` checks the numerical content of 824 files against
[expected.csv](expected.csv). It hashes each array's name, shape, dtype
and bytes in sorted name order. For the box score files it hashes the
family grid, seed, final accuracy and final log score. A timestamp or
a new ZIP container makes no difference to this check.

`score.py` rebuilds all 375 estimates in `transfer.csv` and 2,272 records
in `boxes.csv`. It reads the published files only to compare the results.
The optional `--save` directory must be new.

### What the archive contains

* The three transfer studies have 576 NumPy files. Each holds synthetic
  arrays, including predicted answers and the natural log probabilities
  of the correct answers. For programs, both output words must be right.
  Geometry and probability also have separate union and overlap scores.
  [metrics.py](metrics.py) decodes the experimental conditions and scores
  the predictions. [tables.py](tables.py) pairs conditions within each seed
  and computes the comparisons. [conditions.json](conditions.json) names
  the geometry and probability conditions shared across seeds.
* The box study has 96 two-box prediction files and 152 JSON files with
  final scores by held-out family. The two-box per-example log probabilities
  were stored at lower precision. The table uses the original family scores.
  For the two-box requested-position control and all three-box conditions,
  the saved results are at family level. The archive cannot reconstruct
  individual predictions for these conditions. The training code evaluates
  them again.
* The archive contains no weights. Load the NumPy files with
  `np.load(path, allow_pickle=False)`.

## 3. Train from scratch

The reference environment used Python 3.12.16 on Apple silicon, CPU PyTorch
2.13.0 and NumPy 2.5.2. Each process uses a single training thread.
Use normal Python assertions, without `-O`. Allow a few minutes for a sample,
several CPU-hours for all seeds and at least 1 GB of working space for a full
run, in addition to the Python environment. Run in a new directory each time.

```sh
python -m pip install -r experiments/requirements.txt
python experiments/train.py ../itc-sample --sample --jobs 2
python experiments/compare.py ../itc-sample --sample
python experiments/score.py ../itc-sample --sample
```

The sample fits every reported type of experiment at the first seed of
each cohort, plus the exceptional draw described below. It checks 37
numerical outputs and compares the first seed for all 375 transfer measures
and 172 box-family rows. A single block cannot estimate uncertainty.
For all published seeds, run the following in the same environment.

```sh
python experiments/train.py ../itc-full --all --jobs 2
python experiments/compare.py ../itc-full
python experiments/score.py ../itc-full --save ../itc-full-tables
```

The training commands generate all inputs from seeds. They do not read the
downloaded predictions, published results or reference hashes. Use `--jobs 1`
to reduce peak memory. Exact numerical agreement can depend on the processor,
math libraries and software versions. If a fingerprint differs, run the
scorer with `--save` and examine the per-seed values before interpreting a
difference in the means.

## Experiments and seeds

| Code | Tables | Paired seeds |
| --- | --- | --- |
| [First programming study](transfer-v1/) | 1, 2, 7–9 | 11001–11032 arithmetic, 21001–21032 tanks, 31001–31032 follow-up |
| [Rules and exceptions](transfer-v2/) | 3, 4, 10–13 | 41001–41032 and 51001–51032 standard, 61001–61032 and 71001–71032 withheld pairs |
| [Geometry and probability](geometry-probability/) | 5, 6, 14, 15 | 81001–81032 forward, 91001–91032 reverse, 101001–101032 new questions, 111001–111032 edges and crossed controls |
| [Boxes](box-pilot/) | 16 and Appendix C | 101–116 two boxes, 301–308 three boxes |

The comparison of questions and edge positions reuses the same 32 blocks
as the edge study. In the new-questions study, seed 101021 has no Saturday
count of four in the target training sample. The generator keeps that
original draw. For this seed only, the coverage check requires the observed
set of counts. The model, data and training rule are unchanged.

The code is available under the [MIT License](../LICENSE). The paper,
documentation and synthetic results are under [CC BY 4.0](../LICENSE-CONTENT).
