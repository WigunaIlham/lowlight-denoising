# Lightweight Deep Learning for Low-Light Smartphone Image Denoising

## Overview

This project denoises smartphone sRGB photographs, with a focus on low-light conditions, using
lightweight deep networks that are small enough to run on a CPU. Three models are compared:

| Model | Description | Params |
|-------|-------------|--------|
| A | DnCNN baseline (depth 17, width 64), L1 loss | about 0.56 M |
| B | NAFNet-lite generator, L1 loss | 2 M to 3 M |
| C | Model B fine-tuned from B's best checkpoint with L1 + a small PatchGAN adversarial term | same as B |

Data: **SIDD sRGB only**. SIDD-Small is used for training and the SIDD Validation blocks are the
held-out test set. Train/validation are split by scene number, never by patch.

Low-light focus: SIDD folder names carry a brightness code. Scenes are split into three disjoint
groups (train, val, test). The test group's pairs with brightness `L` (low) are exported as a
separate `test_lowlight` patch cache that is never used for model selection, so every model is
evaluated both on the full SIDD test blocks and on an independent low-light test set.

Models A and B use identical training patches, patch size 128, batch 16, `num_iters`, seed 42,
AdamW (lr 1e-3, cosine decay to 1e-6) and L1 loss.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch            # skip on Kaggle, torch is preinstalled
pip install -e ".[dev]"
python -m pytest
```

## Data preparation

Download SIDD-Small (sRGB) and the SIDD Validation `.mat` blocks yourself; no data is stored in
this repository. SIDD-Small is also on Kaggle as `rajat95gupta/smartphone-image-denoising-dataset`
(about 6.2 GB, 160 pairs; it does **not** include the Validation `.mat` blocks):

```python
import kagglehub
path = kagglehub.dataset_download("rajat95gupta/smartphone-image-denoising-dataset")
# --sidd-root is then <path>/SIDD_Small_sRGB_Only/Data
```
 `--sidd-root` must point at `SIDD_Small_sRGB_Only/Data`, because the scene
folders are scanned as direct children of that directory. Then build the patch caches:

```bash
python scripts/prepare_data.py --sidd-root /path/to/SIDD_Small_sRGB_Only/Data \
    --out data/patches --val-frac 0.1 --test-frac 0.2 --workers 8
```

`--workers N` cuts pairs in N parallel processes (default 1; 12 workers take about 5 minutes on a
16-thread CPU). The caches are about 33k patch pairs, so keep `--out` off a synced folder such as
OneDrive.

Scenes are split by scene number (never by patch): the test group is drawn first (`--test-frac`),
then the val group from the remainder (`--val-frac`); the rest is train. This writes, under
`data/patches/`:

- `train/{noisy,gt}/*.png`: training patches
- `val/{noisy,gt}/*.png`: validation patches, used for model selection (`best.pt`, C step choice)
- `test/{noisy,gt}/*.png`: all patches of the held-out test scene group
- `test_lowlight/{noisy,gt}/*.png`: test-group pairs with brightness `L`
- `split.json`: scene ids per group, patch counts and the arguments used

The script prints the patch count and scene ids per group and fails with an error when the test
group has no low-light pair (change `--seed` or `--test-frac`). **The split is coarse:** SIDD-Small
has only 10 scene numbers, so each group holds very few scenes. Inspect the printed counts and
`split.json` before uploading anything. A non-empty `--out` is refused unless it was built with
identical arguments (a re-run); pass `--overwrite` to delete the old caches and rebuild.

The SIDD Validation `.mat` blocks are a second test set. They are used only by `scripts/eval.py`
and never for checkpoint selection.

## Training

```bash
python scripts/train.py --config configs/a_dncnn.yaml
python scripts/train.py --config configs/b_nafnet.yaml
python scripts/train.py --config configs/b_nafnet.yaml --resume      # continue from out_dir/last.pt
python scripts/train.py --config configs/b_nafnet.yaml --max-steps 500
python scripts/train.py --config configs/b_nafnet.yaml --max-hours 11.5   # stop after 11.5 h, then save
python scripts/train.py --config configs/b_nafnet.yaml --overwrite        # delete the old run first
```

Outputs go to `out_dir` from the config (`runs/<name>`):

- `last.pt`: written every 30 minutes of wall time and at the end of every run (resume point)
- `best.pt`: weights with the best mean validation PSNR on the val patch cache
- `step_<N>.pt`: model C only, written at every validation
- `log.csv`: `step,loss,lr,val_psnr,sec_per_iter` (C: `step,loss_l1,loss_adv,loss_d,val_psnr,sec_per_iter`)

A fresh run (no `--resume`) in an `out_dir` that already has `last.pt` stops with an error; pass
`--resume` to continue it or `--overwrite` to delete `last.pt`, `best.pt`, `step_*.pt` and
`log.csv` first.

`--max-hours H` stops the loop once H hours of wall time have passed, validates at that final
step and writes `last.pt`, so a session can end cleanly and be resumed.

After a crash and `--resume`, `log.csv` may contain duplicate `step` rows (steps after the last
checkpoint run twice). When plotting, dedupe by step keeping the last row, for example
`pd.read_csv("log.csv").drop_duplicates("step", keep="last")`.

`--max-steps` caps the absolute step counter (resuming from step 10 with `--max-steps 15` runs
5 more steps) and validates at its final step, so `best.pt` (and for C `step_<N>.pt`) is
written. The cosine schedule always uses `num_iters` from the config.

## Kaggle runbook

Kaggle sessions are time-limited, so train in batch mode and resume across versions.

`kaggle/train_on_kaggle.ipynb` automates the steps below: it attaches the public SIDD-Small Kaggle
dataset directly (no patch upload needed), builds the patch caches in `/tmp`, writes a copy of the
config with Kaggle paths, copies the previous output for `--resume`, and runs `scripts/train.py
--max-hours 11.5`. Edit the parameter cell (`MODEL`, `MAX_STEPS`, `NUM_ITERS`, `RESUME_FROM`,
`B_BEST`) and run it with **Save Version**. The manual steps are:

1. Upload the patch cache (`data/patches/`) as a Kaggle Dataset and the repository as a second
   Kaggle Dataset. Never put Kaggle tokens or other secrets in the repository.
2. Create a notebook with accelerator **GPU T4 x2** (the code uses one GPU; the P100 has weak
   fp16/AMP support) and attach both datasets. Turn the notebook **Internet setting ON**: it is
   needed for `pip` and for the LPIPS AlexNet weights.
3. Copy the repository to a writable location, install it and run every script from there:
   ```bash
   cp -r /kaggle/input/<repo> /kaggle/working/repo && cd /kaggle/working/repo && pip install -e .
   ```
   Point `patch_dir`, `val_dir` and `out_dir` at the attached data and at
   `/kaggle/working/runs/<name>` (for example a copy of the YAML with those paths), then run
   `python scripts/train.py --config <config>.yaml --max-hours 11.5`. Always pass
   `--max-hours 11.5` so each session stops cleanly before the Kaggle limit.
4. Run it with **Save Version** (batch mode), not interactively, so it keeps running with the
   browser closed. Outputs land in `/kaggle/working/runs/<name>`.
5. To resume after the session limit: create a new notebook version, attach the previous
   version's output as an input, copy `last.pt`, `best.pt`, `step_*.pt` (model C) and `log.csv`
   from `/kaggle/input/<previous-output>/runs/<name>/` into `/kaggle/working/runs/<name>/`, and
   run the same command (with `--max-hours 11.5`) plus `--resume`.

### Model C on Kaggle

C starts from B's best checkpoint. Attach B's output as an input and set `init_from` in your copy
of `configs/c_gan.yaml` to where `best.pt` is mounted, for example
`/kaggle/input/b-nafnet-output/runs/b_nafnet/best.pt`. When resuming C, `init_from` is only used
for the first session; the resume restores everything from `last.pt`.

## Colab runbook

`colab/train_on_colab.ipynb` is the Google Colab equivalent of the Kaggle notebook. Open it from GitHub
(Colab > File > Open notebook > GitHub), choose a **T4 GPU** runtime and add the Colab Secrets
`KAGGLE_USERNAME` / `KAGGLE_KEY` (used once to download SIDD-Small). The patch cache (`patches.tar`) and all
checkpoints live on Google Drive in `MyDrive/lowlight-denoising`, so after a disconnect just re-run all cells:
`--resume` is added automatically when `runs/<model>/last.pt` exists. The parameters (`MODEL`, `MAX_STEPS`,
`NUM_ITERS`, `B_BEST`) match the Kaggle notebook. For the pilot, delete `runs/<model>` on Drive before the real run.

## Pilot and num_iters

`num_iters` must be identical for A and B and is chosen from a short pilot (plan Task 7, Step 7).
This is a manual step on a Kaggle GPU:

1. Run `python scripts/train.py --config configs/a_dncnn.yaml --max-steps 500` and the same for
   `configs/b_nafnet.yaml`.
2. Read the `sec_per_iter` column of each `log.csv` (use the median).
3. Set `num_iters` in **both** YAMLs to
   `floor(budget_hours * 3600 / max(sec_per_iter_A, sec_per_iter_B))`, rounded down to a
   multiple of `val_every`, and commit as `chore: set num_iters from pilot`.

The `num_iters: 100000` values in `configs/a_dncnn.yaml` and `configs/b_nafnet.yaml` are
placeholders until the pilot is done. Likewise `num_iters: 20000` in `configs/c_gan.yaml` is a
placeholder fine-tuning budget; set it from the pilot (and after B is trained). Delete the pilot
`runs/` outputs before the real run, or use a different `out_dir`, so `last.pt` from the pilot
is not resumed by accident.

## Results

**No numbers have been produced yet.** The evaluation code is implemented and tested on synthetic
data only. SIDD data and trained checkpoints are not available in this repository, so the table
below is an empty template. Run the commands below (Kaggle CPU or local) to fill it in.

### Test sets

- `sidd_val_blocks`: the official SIDD Validation blocks (`.mat`). Test only.
- `test`: all patches of the held-out test scene group (`data/patches/test`).
- `test_lowlight`: the low-light subset (brightness `L`) of that group (`data/patches/test_lowlight`).

`test` and `test_lowlight` come from scenes never used for training or selection. The `testset`
column of each row names the set. Checkpoints are never selected on these sets.

### Commands

Set the two `.mat` paths once, then run each block. Every command appends one row to
`results/results.csv`. `--label` sets the `model` column. Use `--no-lpips` only for offline smoke
tests; the default computes LPIPS (AlexNet weights must be available).

```bash
NOISY=ValidationNoisyBlocksSrgb.mat
GT=ValidationGtBlocksSrgb.mat

# --- test set 1: sidd_val_blocks ---
python scripts/eval.py --model noisy --label "Input noisy" --val-noisy $NOISY --val-gt $GT
python scripts/eval.py --config configs/a_dncnn.yaml  --ckpt runs/a_dncnn/best.pt  --label A --val-noisy $NOISY --val-gt $GT
python scripts/eval.py --config configs/b_nafnet.yaml --ckpt runs/b_nafnet/best.pt --label B --val-noisy $NOISY --val-gt $GT
python scripts/eval.py --config configs/c_gan.yaml    --ckpt runs/c_gan/best.pt    --label C --val-noisy $NOISY --val-gt $GT
# C best-LPIPS checkpoint: pick N = the step_<N>.pt with the lowest LPIPS (see below)
python scripts/eval.py --config configs/c_gan.yaml --ckpt runs/c_gan/step_<N>.pt --label "C (best LPIPS)" --val-noisy $NOISY --val-gt $GT

# --- test sets 2 and 3: test and test_lowlight (repeat for each) ---
for SET in test test_lowlight; do
  python scripts/eval.py --model noisy --label "Input noisy" --patch-dir data/patches/$SET
  python scripts/eval.py --config configs/a_dncnn.yaml  --ckpt runs/a_dncnn/best.pt  --label A --patch-dir data/patches/$SET
  python scripts/eval.py --config configs/b_nafnet.yaml --ckpt runs/b_nafnet/best.pt --label B --patch-dir data/patches/$SET
  python scripts/eval.py --config configs/c_gan.yaml    --ckpt runs/c_gan/best.pt    --label C --patch-dir data/patches/$SET
  python scripts/eval.py --config configs/c_gan.yaml --ckpt runs/c_gan/step_<N>.pt --label "C (best LPIPS)" --patch-dir data/patches/$SET
done
```

Add `--out <file>` to change the CSV path (default `results/results.csv`).

Choosing the C best-LPIPS step: C saves `step_<N>.pt` every `val_every` steps. Evaluate each
`step_<N>.pt` on the **validation** patch cache (`data/patches/val`, not a test set) and write
those rows to a separate file, not to `results.csv`:

```bash
python scripts/eval.py --config configs/c_gan.yaml --ckpt runs/c_gan/step_<N>.pt \
    --label "C step <N>" --patch-dir data/patches/val --out results/c_step_selection.csv
```

Choose the step with the lowest LPIPS in `results/c_step_selection.csv`, then evaluate only that
checkpoint on the three test sets above.

### CPU timing protocol

Timing is recorded by the same command (not for the `noisy` row). It runs on a CPU copy of the
model: batch 1, input 256x256, `torch.set_num_threads(4)`, 10 warm-up runs, median (and p90) of
50 runs under `torch.inference_mode()`, and the CPU model string is stored in the `cpu` column.
Run all rows on one fixed machine so the timings are comparable. The previous thread count is
restored afterwards.

### Results table (empty template)

| model | checkpoint | testset | params | psnr | ssim | lpips | median_ms | p90_ms | threads | cpu |
|-------|------------|---------|--------|------|------|-------|-----------|--------|---------|-----|
|       |            |         |        |      |      |       |           |        |         |     |

### Model C verdict rule

C is reported as failed if PSNR(C) < PSNR(B) - 1.0 dB and LPIPS(C) >= LPIPS(B), or if visual
crops show textures absent from GT. Apply it to the filled table and write the verdict here.

Verdict: _pending, no results yet._
