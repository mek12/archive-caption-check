# Archive Caption Check

Checks each person and place in a news caption against the photo and a news archive, and answers **supported**, **conflict** or **cannot verify**. It is built to stay reliable when an archive record itself carries a wrong name.

Practical project for YZM5110 Multimodal Learning, December 2026. Report: [`report/Kocak_YZM5110_Practical.pdf`](report/Kocak_YZM5110_Practical.pdf). Submitted version: tag `v1.0`.

A verdict is a reason to look again, not proof. The system does not judge whether a story is true and has no face recognition.

## Main result

Test AUC (%), mean of five seeds. The three columns on the right use the test photos whose archive can be corrupted.

| System | Clean archive, all photos | One wrong record | Wrong caption (error type not used in training) | Three wrong records |
|---|---:|---:|---:|---:|
| Photo + caption, no archive | 81.5 | 84.2 | 84.2 | **84.2** |
| Standard training | **86.1** | 67.2 | 69.7 | 58.4 |
| Standard + best filter, no training | 84.3 | 76.2 | 85.5 | 69.2 |
| Robust training (proposed) | 85.3 | **85.6** | **86.5** | 82.4 |

With three wrong records, not using the archive is better. Blurred, heavily compressed and blank photos remain a weakness. The report gives all results and limits.

## Quick start: small public example

Needs Python 3.10 or 3.11, about 3 GB of free memory and an internet connection on the first run, which downloads two public encoders. No GPU, dataset or account is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_mini.py
```

The script checks six captions against 52 openly licensed photos and compares the verdicts with the recorded ones. Case 6 is a recorded **error** of the model. This archive is far too small to measure quality; it only shows that everything runs.

To try it in the browser, run the next command and open http://127.0.0.1:8765:

```bash
python demo/app.py --mini
```

## Full demo

`python demo/app.py` uses the 53,077-photo archive. It needs the DGM4 photos in `data/dgm4/origin/` and `rows.jsonl`, `img.npy` and `txt.npy` from the full experiment in `data/dgm4/full/`. `run_all.sh` writes these three files to `data/full/`; to use them there, run `python demo/app.py --data data/full`. After the encoders have been downloaded once, set `HF_HUB_OFFLINE=1` to run without internet.

| Case | What it shows | Evidence in the report |
|---|---|---|
| 1 Correct caption | photo, caption and archive agree | Table 4 |
| 2 Wrong name | conflict between photo and text | Table 4 |
| 3 Wrong name and wrong archive record | the contribution: robust and standard model side by side | Tables 5 to 9 |
| 4 Archive has no record | missing evidence | Table 8 |
| 5 Blurred photo | degraded input | Table 10 |
| 6 Error the model misses | failure | Section 6.7 |

The cases were chosen by hand to show each behaviour clearly. `python scripts/check_demo.py` compares the local verdicts with saved server verdicts and measures time and memory.

**Fallback recording:** [`demo/recording.mov`](demo/recording.mov) shows the six cases of the small public example.

## Data access

DGM4 is on Hugging Face: <https://huggingface.co/datasets/rshaojimmy/DGM4>, revision `9efd3f1ca14cb1dac1692cdce0beea6844b968a6`. Only `metadata/{train,val,test}.json` and the four archives in `origin/` are needed.

```
data/dgm4/metadata/train.json, val.json, test.json
data/dgm4/origin/bbc.zip, guardian.zip, usa_today.zip, washington_post.zip     (or the extracted folders)
```

The news photos belong to their publishers and are not part of this repository.

## Full experiment

Needs an NVIDIA GPU. The submitted results were made with Python 3.11, PyTorch 2.5.1 (CUDA 12.1) and one RTX A6000. Training all models takes about 15 minutes after the embeddings exist; embedding 77,426 photos takes longer and depends on the disk.

```bash
DGM4=data/dgm4 bash run_all.sh 0
```

The number is the GPU id. Finished steps are skipped on a second run. New models go to `models/rerun` and results to `results/rerun`.

| Step | Script |
|---|---|
| Names and SigLIP2 embeddings | `scripts/dgm4_prepare.py` |
| True and false captions | `scripts/build_examples.py` (seed 42) |
| Archive evidence, clean and corrupted | `scripts/build_evidence.py` (seed 0) |
| Training, seeds 0 to 4 | `scripts/train.py` |
| Scores, thresholds, bootstrap | `scripts/evaluate.py` |
| Degraded photos | `scripts/robustness.py` |
| Filtering instead of training | `scripts/filter_baseline.py` |

**Configuration.** Model variants and training mixes are in `VARIANTS` in `scripts/verifier.py`. Training settings are the defaults in `scripts/train.py`, and each checkpoint stores its own settings, seed and history. Demo thresholds are in `demo/config.json`.

## Report tables and figures

```bash
python scripts/make_report_assets.py
cd report && tectonic report.tex
```

The first command recreates every result table and figure and most quoted results from `results/`. It needs no GPU or dataset.

| File in `results/` | Content |
|---|---|
| `test_final.json` | final test results |
| `test_predictions.npz` | per-claim verdicts and confidence on the clean archive |
| `val_v1.json` | first design, including the idea that failed |
| `val_v2.json`, `val_v3.json` | validation of the final design, without and with the unseen error type |
| `filter_test.json` | filtering records at inference time instead of training |
| `robustness_test.json` | degraded photos |
| `error_breakdown.json`, `error_cases.json` | failure analysis, 60 random errors (photo ids, no captions) |
| `external_check.json` | nine photos from another source |
| `demo_check.json` | laptop speed, memory and agreement with the server |
| `training_log.txt` | training time and stopping epoch of each model |
| `archive_test.json` | first go/no-go experiment |

In `val_v1.json`, `binary_confidence`, `no_evidence_removal` and `full` are the variants now called `standard`, `three_class_intact` and `three_class`.

## Limits of reproducibility

- The encoders are downloaded from Hugging Face at fixed revisions: `google/siglip2-base-patch16-256` at `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` and `dslim/bert-base-NER` at `d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc`. If they were removed, the embeddings could not be recomputed exactly.
- Seeds are fixed, but GPU type and half precision cause small differences. On 120 test cases the Mac gave the same verdicts as the server, with confidence differences of up to 0.055.
- The system calls no online service at run time.

## Other files

[`AI_USE.md`](AI_USE.md): use of AI tools. [`NOTICE.md`](NOTICE.md): data, models and licences. [`examples/mini/ATTRIBUTION.csv`](examples/mini/ATTRIBUTION.csv): author and licence of every example photo.
