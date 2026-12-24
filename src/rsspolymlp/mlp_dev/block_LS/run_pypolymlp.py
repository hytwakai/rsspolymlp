"""Command lines for developing polynomial MLP from file using online algorithm."""

import argparse
import signal
import time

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

    args = parser.parse_args()
    np.set_printoptions(legacy="1.21")
    print_credit()

    verbose = True
    polymlp = PypolymlpRev(verbose=verbose)
    polymlp.load_parameter_file(args.infile)
    if verbose:
        polymlp.print_params()
    polymlp.save_params(filename="polymlp_params.yaml")

    t1 = time.time()
    polymlp.fit_block()
    polymlp.save_mlp(filename="polymlp.yaml")
    t2 = time.time()

    if verbose:
        print("Regression: update model", flush=True)
        print("elapsed_time:", flush=True)
        print("  features, fit:      ", "{:.3f}".format(t2 - t1), "(s)", flush=True)


if __name__ == "__main__":
    run()
