#!/usr/bin/env python3
"""Train one AutoBNN MCMC model on a simple CSV dataset.

The CSV should contain one predictor column and one response column. An
optional uncertainty column can be used with AutoBNN's known-noise likelihood.
This script intentionally does not compute derivatives or barrier metrics.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autobnn import estimators


def load_csv(path: Path, x_col: str, y_col: str, yerr_col: str | None):
    df = pd.read_csv(path)
    missing = [col for col in [x_col, y_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in {path}: {missing}")

    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    yerr = None
    if yerr_col:
        if yerr_col not in df.columns:
            raise ValueError(f"Missing uncertainty column in {path}: {yerr_col}")
        yerr = df[yerr_col].to_numpy(dtype=float)

    finite = np.isfinite(x) & np.isfinite(y)
    if yerr is not None:
        finite &= np.isfinite(yerr) & (yerr > 0)
    x, y = x[finite], y[finite]
    yerr = None if yerr is None else yerr[finite]

    if x.size < 3:
        raise ValueError("Need at least three finite data points.")

    order = np.argsort(x)
    x, y = x[order], y[order]
    yerr = None if yerr is None else yerr[order]
    return x, y, yerr


def standardize(values: np.ndarray):
    shift = float(np.mean(values))
    scale = float(np.std(values))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return (values - shift) / scale, scale, shift


def transform_y(y: np.ndarray, yerr: np.ndarray | None, transform: str):
    if transform == "identity":
        return y, yerr

    if np.any(y <= 0):
        raise ValueError("--y-transform log requires strictly positive y values.")
    y_t = np.log(y)
    yerr_t = None
    if yerr is not None:
        yerr_t = yerr / np.maximum(y, 1e-30)
    return y_t, yerr_t


def inverse_transform_y(y_t: np.ndarray, transform: str):
    if transform == "identity":
        return y_t
    if transform == "log":
        return np.exp(y_t)
    raise ValueError(f"Unknown y transform: {transform}")


def predict_samples(bnn_est, x_pred: np.ndarray, scales: tuple[float, float, float, float], transform: str):
    x_scale, x_shift, y_scale, y_shift = scales
    x_pred = np.asarray(x_pred, dtype=float)

    def predict_one(params, x_value):
        x_norm = (x_value - x_shift) / x_scale
        x_batch = jnp.atleast_2d([[x_norm]])
        y_norm = bnn_est.net_.apply(params, x_batch).squeeze()
        y_t = y_norm * y_scale + y_shift
        if transform == "log":
            return jnp.exp(y_t)
        return y_t

    pred = jax.vmap(
        lambda params: jax.vmap(lambda x_value: predict_one(params, x_value))(x_pred)
    )(bnn_est.params_)
    return np.asarray(pred)


def save_outputs(
    out_dir: Path,
    args: argparse.Namespace,
    x: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray | None,
    x_pred: np.ndarray,
    y_samples: np.ndarray,
    scales: tuple[float, float, float, float],
    bnn_est,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    y_mean = np.mean(y_samples, axis=0)
    y_lo, y_hi = np.percentile(y_samples, [2.5, 97.5], axis=0)

    h5_path = out_dir / "bnn_fit.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("x_train", data=x)
        f.create_dataset("y_train", data=y)
        if yerr is not None:
            f.create_dataset("y_err", data=yerr)
        f.create_dataset("x_pred", data=x_pred)
        f.create_dataset("y_mean", data=y_mean)
        f.create_dataset("y_samples", data=y_samples, compression="gzip")
        f.attrs.update(
            {
                "kernel": args.kernel,
                "likelihood_model": args.likelihood_model,
                "width": int(args.width),
                "num_chains": int(args.num_chains),
                "num_draws": int(args.num_draws),
                "num_warmup": int(args.num_warmup),
                "random_state": int(args.random_state),
                "y_transform": args.y_transform,
                "x_scale": float(scales[0]),
                "x_shift": float(scales[1]),
                "y_scale": float(scales[2]),
                "y_shift": float(scales[3]),
            }
        )

    with (out_dir / "bnn_params.pkl").open("wb") as f:
        pickle.dump(jax.device_get(bnn_est.params_), f)

    summary = pd.DataFrame(
        {
            "x": x_pred,
            "y_mean": y_mean,
            "y_lower_95": y_lo,
            "y_upper_95": y_hi,
        }
    )
    summary.to_csv(out_dir / "bnn_fit_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_pred, y_mean, color="tab:blue", lw=2, label="BNN mean")
    ax.fill_between(x_pred, y_lo, y_hi, color="tab:blue", alpha=0.2, label="95% interval")
    if yerr is None:
        ax.scatter(x, y, color="black", s=25, label="data", zorder=3)
    else:
        ax.errorbar(x, y, yerr=yerr, fmt="o", color="black", ms=4, capsize=2, label="data")
    ax.set_xlabel(args.x_col)
    ax.set_ylabel(args.y_col)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "bnn_fit.png", dpi=200)
    plt.close(fig)

    return h5_path


def main():
    parser = argparse.ArgumentParser(description="Train one AutoBNN on a CSV file.")
    parser.add_argument("--csv", type=Path, required=True, help="CSV with x/y columns.")
    parser.add_argument("--x-col", default="x")
    parser.add_argument("--y-col", default="y")
    parser.add_argument("--yerr-col", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("bnn_output"))
    parser.add_argument("--kernel", default="sum_of_changepoints")
    parser.add_argument("--likelihood-model", default="normal_likelihood_lognormal_noise")
    parser.add_argument("--y-transform", choices=("identity", "log"), default="identity")
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--num-chains", type=int, default=4)
    parser.add_argument("--num-draws", type=int, default=100)
    parser.add_argument("--num-warmup", type=int, default=1000)
    parser.add_argument("--distributed", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument("--num-pred", type=int, default=300)
    args = parser.parse_args()

    x, y, yerr = load_csv(args.csv, args.x_col, args.y_col, args.yerr_col)
    y_train_t, yerr_t = transform_y(y, yerr, args.y_transform)

    x_norm_1d, x_scale, x_shift = standardize(x)
    y_norm_1d, y_scale, y_shift = standardize(y_train_t)
    x_norm = x_norm_1d[..., None]
    y_norm = y_norm_1d[..., None]

    if args.likelihood_model == "normal_likelihood_known_noise":
        if yerr_t is None:
            raise ValueError("--likelihood-model normal_likelihood_known_noise requires --yerr-col.")
        yerr_norm = (yerr_t / y_scale)[..., None]
        obs_train = np.concatenate([y_norm, yerr_norm], axis=1)
    else:
        obs_train = y_norm

    x_min = float(np.min(x) if args.x_min is None else args.x_min)
    x_max = float(np.max(x) if args.x_max is None else args.x_max)
    x_pred = np.linspace(x_min, x_max, int(args.num_pred))

    seed = jax.random.PRNGKey(int(args.random_state))
    estimator = estimators.AutoBnnMCMCEstimator(
        args.kernel,
        likelihood_model=args.likelihood_model,
        seed=seed,
        periods=(float(np.max(x) - np.min(x)),),
        width=int(args.width),
        num_chains=int(args.num_chains),
        num_draws=int(args.num_draws),
        num_warmup=int(args.num_warmup),
        distributed=int(args.distributed),
    )

    print(f"Loaded {len(x)} points from {args.csv}")
    print(f"Training AutoBNN kernel={args.kernel} likelihood={args.likelihood_model}")
    start = time.time()
    estimator = estimator.fit(x_norm, obs_train)
    print(f"Finished training in {time.time() - start:.1f} seconds")

    scales = (x_scale, x_shift, y_scale, y_shift)
    y_samples = predict_samples(estimator, x_pred, scales, args.y_transform)
    h5_path = save_outputs(args.out_dir, args, x, y, yerr, x_pred, y_samples, scales, estimator)
    print(f"Wrote {h5_path}")
    print(f"Wrote {args.out_dir / 'bnn_fit.png'}")


if __name__ == "__main__":
    main()
