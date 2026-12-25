"""Command lines for developing polynomial MLP from file using online algorithm."""

import argparse
import glob
import os
import shutil
import signal
import time

import yaml
import numpy as np

from pypolymlp.core.utils import print_credit
from rsspolymlp.mlp_dev.block_LS.pypolymlp_rev import PypolymlpRev


def run():

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--infile",
        nargs="*",
        type=str,
        default=["polymlp.in"],
        help="Input file name",
    )
    parser.add_argument(
        "--coeff_batch",
        type=int,
        default=None,
        help="",
    )
    parser.add_argument(
        "--data_batch_ratio",
        type=float,
        default=1.0,
        help="",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=30,
        help="",
    )
    parser.add_argument(
        "--no_random",
        action="store_true",
        help="",
    )

    args = parser.parse_args()
    np.set_printoptions(legacy="1.21")
    print_credit()

    verbose = True
    polymlp = PypolymlpRev(verbose=verbose)
    polymlp.load_parameter_file(args.infile)
    if verbose:
        polymlp.print_params()
    polymlp.save_params(filename="polymlp_params.yaml")

    n_features = polymlp.n_features
    coefs = np.zeros(n_features)

    if args.coeff_batch is None:
        coeff_batch = int(np.ceil(n_features / 10))
    else:
        coeff_batch = args.coeff_batch
    n_batches = (n_features + coeff_batch - 1) // coeff_batch

    if args.no_random:
        random_indices = np.arange(n_features)
    else:
        random_indices = np.random.permutation(n_features)

    with open("polymlp_params.yaml", "r") as f:
        data = yaml.safe_load(f)
    target_ids = [
        feature["id"]
        for feature in data["features"]
        if len(set(feature["atomtype_pair_ids"])) == 1
    ]
    print(len(target_ids))

    t1 = time.time()
    for i in range(args.max_iter):
        if i > 0:
            if i > n_batches and not args.no_random:
                random_indices = np.random.permutation(n_features)
                start = 0
                end = coeff_batch
            else:
                batch_idx = i % n_batches
                start = int(batch_idx * coeff_batch)
                end = int(min(start + coeff_batch, n_features))

            selected_coefs_idxs = sorted(random_indices[start:end])
        else:
            selected_coefs_idxs = target_ids

        polymlp.fit_block(
            coefs=coefs,
            selected_coefs_idxs=selected_coefs_idxs,
            data_batch_ratio=args.data_batch_ratio,
        )

        polymlp.save_mlp(filename="polymlp.yaml")
        t2 = time.time()
        polymlp.estimate_error_block()
        t3 = time.time()
        polymlp.save_errors(filename="polymlp_error.yaml")

        os.makedirs(f"iter_{i + 1}", exist_ok=True)
        shutil.copy("polymlp_error.yaml", f"iter_{i + 1}")
        for file_name in glob.glob("polymlp.yaml*"):
            shutil.copy(file_name, f"iter_{i + 1}")
        shutil.copytree("predictions", f"iter_{i + 1}/predictions", dirs_exist_ok=True)

        if verbose:
            print("Regression: best model", flush=True)
            print("  alpha: ", polymlp.summary.alpha, flush=True)
            print("elapsed_time:", flush=True)
            print("  features, fit:      ", "{:.3f}".format(t2 - t1), "(s)", flush=True)
            print("  error:              ", "{:.3f}".format(t3 - t2), "(s)", flush=True)

    t_all = time.time()

    if verbose:
        print("Regression: update model", flush=True)
        print("elapsed_time:", flush=True)
        print("  features, fit:      ", "{:.3f}".format(t_all - t1), "(s)", flush=True)


if __name__ == "__main__":
    run()
