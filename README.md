# Simple AutoBNN Training Example

This folder is a minimal handoff for training one AutoBNN model on arbitrary
one-dimensional data. It intentionally does not compute derivatives, barrier
distributions, Wong fits, or paper-specific metrics.

The input is a CSV with columns like:

```text
x,y,y_err
0.0,0.950,0.080
0.5,1.182,0.080
```

`y_err` is optional unless you choose AutoBNN's known-noise likelihood.

## Install

Your GitHub account must have access to:

```text
git@github.com:aaron-philip/autobnn-barrier.git
```

Make sure SSH access works:

```bash
ssh -T git@github.com
```

Then create an environment and install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your Python installation sees packages from `~/.local`, use a clean
environment or set:

```bash
export PYTHONNOUSERSITE=1
```

This avoids accidentally mixing incompatible JAX/Oryx/AutoBNN versions.

If you prefer conda:

```bash
conda create -n autobnn-simple python=3.10 pip
conda activate autobnn-simple
python -m pip install -r requirements.txt
```

## Quick Test

Run this command from this folder:

```bash
python train_bnn_csv.py \
  --csv sample_data.csv \
  --x-col x \
  --y-col y \
  --yerr-col y_err \
  --out-dir output/sample_fit \
  --kernel sum_of_changepoints \
  --likelihood-model normal_likelihood_lognormal_noise \
  --width 20 \
  --num-chains 2 \
  --num-draws 20 \
  --num-warmup 20
```

The small warmup/draw settings are only for a fast smoke test. For real runs,
use something closer to:

```bash
python train_bnn_csv.py \
  --csv my_data.csv \
  --x-col energy \
  --y-col cross_section \
  --yerr-col uncertainty \
  --out-dir output/my_fit \
  --kernel sum_of_changepoints \
  --likelihood-model normal_likelihood_lognormal_noise \
  --width 50 \
  --num-chains 4 \
  --num-draws 100 \
  --num-warmup 1000
```

## Positive Data And Log Training

For positive-valued data, you can train the BNN on `log(y)` and transform
predictions back to the original scale:

```bash
python train_bnn_csv.py \
  --csv my_positive_data.csv \
  --x-col x \
  --y-col y \
  --yerr-col y_err \
  --y-transform log \
  --out-dir output/log_fit
```

This mirrors the log-space cross-section training used in the barrier work, but
still only returns function predictions.

## Known-Noise Likelihood

If you want the likelihood to use supplied measurement uncertainties, use:

```bash
python train_bnn_csv.py \
  --csv my_data.csv \
  --x-col x \
  --y-col y \
  --yerr-col y_err \
  --likelihood-model normal_likelihood_known_noise
```

For other likelihoods, `--yerr-col` is only used for plotting.

## Outputs

The output directory contains:

- `bnn_fit.h5`: training data, prediction grid, posterior mean, and posterior
  samples.
- `bnn_fit_summary.csv`: prediction grid with mean and 95% interval.
- `bnn_params.pkl`: raw MCMC parameter samples.
- `bnn_fit.png`: quick visual check.

The HDF5 layout is:

```text
x_train
y_train
y_err              # only if provided
x_pred
y_mean
y_samples          # shape: posterior_samples x prediction_points
```

## Notes

- The script assumes a single predictor column. For multivariate inputs, the
  normalization and prediction helper need a small generalization.
- `sum_of_changepoints` is a good default because it is the model used most
  often in the barrier project. Other AutoBNN kernels supported by your fork can
  be passed through `--kernel`.
- The first run can be slow because JAX compiles code.
