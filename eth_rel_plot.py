"""
Script to plot the ratios with redshift. Uses data from `compute_ratio_jla.py`
This script also does combined ratio plot for multiple SNe.
The functioning of `eth_rel_plot_combined.py` is merged into this script.

Author: Sourav Das

The code runs with the following arguments::

    python3 eth_rel_plot.py --data-file <data_file_path or paths>
            [--zmin 0.0] [--zmax 1.3] --plot-dir plots
            [--offset 0.0] --flatten

E.g run::

    python3 eth_rel_plot.py --data-file data/JLA_0.41_1.03_0.72.txt --plot-dir plots
    python3 eth_rel_plot.py --data-file ./data/JLA_0.41_1.03_0.72.txt
            --zmin 0.0 --zmax 1.3 --plot-dir plots --flatten
    python3 eth_rel_plot.py --data-file data/JLA_0.41_1.03_0.72.txt
            data/DESY5_0.41_1.03_0.72.txt --zmin 0.0 --zmax 1.3 --plot-dir plots
            --offset 0.1

Saves plots in supplied directory by `--plot-dir` flag.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Logging config
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
)
logger = logging.getLogger(__name__)
# Suppress Matplotlib INFO logs —
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# ZMIN, ZMAX = 0.0, 1.3  # only used for plotting

# Argument parsing
def parse_arguments():
    """
    Parses CLI arguments and returns data file path and z limits for plotting.
    Returns:
        tuple: (
            data_file_path: Path,
            bao_data_file_path: Path,
            args: argparse.Namespace,
            combined_mode: bool,
        )
    """
    parser = argparse.ArgumentParser(prog=sys.argv[0])
    parser.add_argument('--data-file', nargs='+', help='data file name(s)')
    parser.add_argument(
        '--zmin', type=float, default=0.0, help='Minimum z value for plotting'
    )
    parser.add_argument(
        '--zmax', type=float, default=1.3, help='Maximum z value for plotting'
    )
    parser.add_argument('--plot-dir', help='Directory where to save save plot')
    parser.add_argument(
        '--flatten',
        help='Flatten the eth_rel_plot to straight line w.r.t y=1 line',
        action='store_true',
    )
    parser.add_argument(
        '--offset',
        type=float,
        default=0.0,
        help='Offset values for very nearby points (only for multiple data files)',
    )

    args = parser.parse_args()

    if args.zmin >= args.zmax:
        parser.error(
            f"Invalid range: zmin ({args.zmin}) must be less than zmax ({args.zmax})."
        )

    combined_mode = False
    if len(args.data_file) > 1:
        combined_mode = True
    else:
        # offset rule for single file mode
        if args.offset != 0.0:
            parser.error(
                '--offset can only be set when there are multiple --data-file arguments'
            )

    # Initialization for paths
    data_file_paths = list(range(len(args.data_file)))
    bao_data_file_paths = list(range(len(args.data_file)))

    for ii, data_file in enumerate(args.data_file):
        data_file_path = Path(data_file).resolve()
        bao_data_file_path = (
        "/".join(data_file.split('/')[:-1] 
                 + ['BAO_' + data_file.split('/')[-1],])
        )
        bao_data_file_path = Path(bao_data_file_path).resolve()
        logger.info(f"SN Data file: {data_file_path}")
        logger.info(f"BAO Data file: {bao_data_file_path}")
        data_file_paths[ii] = data_file_path
        bao_data_file_paths[ii] = bao_data_file_path

    logger.info(f"Z range (plotting): [{args.zmin}, {args.zmax}]")
    logger.info(f"Combined plot mode: {combined_mode}")

    return data_file_paths, bao_data_file_paths, args, combined_mode

def compute_ratio_of_ratios(dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err):
    """
    Convention: Always keep z_fixed in the denominator
    Pass in either floats or numpy array
    """
    err = np.sqrt((dL_ratio_err/dL_ratio)**2 + (dA_ratio_err/dA_ratio)**2)

    return dL_ratio/dA_ratio, err * dL_ratio/dA_ratio

def normalize_ratio(quantity, z_numerator, z_denominator):
    """
    Normalize any quantity by [(1+z_i)/(1+z_ref)]^2
    Returns normalized quantity
    """
    norm_q = quantity/(((1+z_numerator)/(1+z_denominator))**2)

    return norm_q

def main():
    DATA_FILE_PATH, BAO_DATA_FILE_PATH, args, combined_mode = parse_arguments()
    ZMIN, ZMAX = args.zmin, args.zmax
    IMG_DIR = args.plot_dir
    OFFSET = args.offset
    # print(f'File read: {DATA_FILE_PATH}')
    # print(f'File read: {BAO_DATA_FILE_PATH}')

    # Checking whether plot directory exist to save plots
    if not os.path.exists(IMG_DIR):
        os.makedirs(IMG_DIR)

    z_arr = np.linspace(ZMIN, ZMAX)
    plt.figure(figsize=(10, 8), dpi=500)

    # Get the default color cycler to loop over and plot diff colored points
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']

    # offset very nearby points
    offset = 0.0
    direction_factor = 1

    for indx in range(len(DATA_FILE_PATH)):
        if indx % 2 == 1:
            offset = OFFSET * direction_factor * ((indx + 1) // 2)
            direction_factor = -1
        else:
            offset = OFFSET * direction_factor * ((indx + 1) // 2)
            direction_factor = 1

        # select a color for current dataset
        current_color = colors[indx % len(colors)]

        # Reading data to plot from file
        sn_df = pd.read_csv(DATA_FILE_PATH[indx], sep=r'\s+', escapechar='#')
        bao_df = pd.read_csv(f'{BAO_DATA_FILE_PATH[indx]}', sep=r'\s+', escapechar='#')
        sn_df.columns = sn_df.columns.str.strip()
        bao_df.columns = bao_df.columns.str.strip()
        sn_dataset_file_name = DATA_FILE_PATH[indx]._str.split('/')[-1]
        sn_dataset_name = sn_dataset_file_name.split('_')[0]
        print(sn_dataset_name)
        z_min_fit = float(sn_dataset_file_name.split('_')[1])
        z_max_fit = float(sn_dataset_file_name.split('_')[2])
        print(f"Dataframe read from file: \n{sn_df}")
        print(f"SN dataset: {sn_dataset_name} in z range {z_min_fit} to {z_max_fit}\n")
        print(f"Dataframe (BAO) read from file: \n{bao_df}")

        # numpyfication
        z_numerator = sn_df.z_numerator.to_numpy()
        z_denominator = sn_df.z_denominator.to_numpy()
        dL_ratio = sn_df.dL_ratio.to_numpy()
        dL_ratio_err = sn_df.dL_ratio_err.to_numpy()

        dA_ratio = bao_df.dA_ratio.to_numpy()
        dA_ratio_err = bao_df.dA_ratio_err.to_numpy()

        print(f"Ratio pairs found: {z_numerator.size}")

        Rx_by_Rfixed, Rx_by_Rfixed_err = compute_ratio_of_ratios(
            dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err
        )
        print(Rx_by_Rfixed, Rx_by_Rfixed_err)

        if indx == 0:
            # plotting the model line only once
            # using ternary inside plt.plot() to plot non-flat/flat
            plt.plot(
                z_arr,
                (
                    ((1+z_arr)/(1+z_denominator[0]))**2
                    if not args.flatten
                    else normalize_ratio(
                        ((1+z_arr)/(1+z_denominator[0]))**2,
                        z_arr,
                        z_denominator[0]
                    )
                ),
                'k-',
                label=r'$\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$'
            )

        label_added = False  # only one label per dataset in the legend
        logger.info('indx, %s; offset: %s', indx, offset)

        for ii in range(dL_ratio.size):
            # using ternary again at multiple spots
            # all quantities may be pre-computed later at if-else blocks and
            # then be coded up to remove inline ternary expressions
            label_text = sn_dataset_name if not label_added else ""
            if combined_mode: label_pre = ''
            else:
                label_pre = rf'$\frac{{D_L(z_{ii+1})/D_L(z_{{\rm ref}})}}{{D_A(z_{ii+1})/D_A(z_{{\rm ref}})}}$'
            plt.errorbar(
                z_numerator[ii]+offset,
                (
                    Rx_by_Rfixed[ii]
                    if not args.flatten
                    else normalize_ratio(
                        Rx_by_Rfixed[ii], z_numerator[ii], z_denominator[0]
                    )
                ),
                (
                    Rx_by_Rfixed_err[ii]
                    if not args.flatten
                    else normalize_ratio(
                        Rx_by_Rfixed_err[ii], z_numerator[ii], z_denominator[0]
                    )
                ),
                fmt='.',
                color=current_color,
                # label=rf'$\frac{{D_L(z_{ii+1})/D_L(z_{{\rm ref}})}}{{D_A(z_{ii+1})/D_A(z_{{\rm ref}})}}$',
                label=f'{label_pre}{label_text}',
                capsize=3
            )
            label_added = True

    plt.xlabel(r'$z$', fontsize=18)
    # plt.ylabel(r'$\frac{D_{L}(z)/D_{L}(z_{\rm ref})}{D_{A}(z)/D_{A}(z_{\rm ref})}$', fontsize=18)
    plt.ylabel(
        r'$\mathcal{R}(z, z_{\rm ref})$'
        if not args.flatten
        else r'$\mathcal{R}(z, z_{\rm ref})\Bigg/\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$',
        fontsize=18,
    )
    plt.legend(ncols=3, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    # file name suffix for non-flat/flat mode
    sufx = '_flat' if args.flatten else ''
    if combined_mode:
        plt.title(rf'$z_{{\rm ref}}$: {z_denominator[0]}, combined dataset', fontsize=18)
        plt.savefig(f'{IMG_DIR}/plot_model_combined{sufx}.png')
    else:
        plt.title(rf'$z_{{\rm ref}}$: {z_denominator[0]}, {z_min_fit:.2f} to {z_max_fit:.2f}', fontsize=18)
        plt.savefig(f'{IMG_DIR}/plot_model_{sn_dataset_file_name.removesuffix('.txt')}{sufx}.png')

if __name__ == '__main__':
    main()
