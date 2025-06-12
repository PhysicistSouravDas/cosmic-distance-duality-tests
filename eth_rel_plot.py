"""
Script to plot the ratios with redshift. Uses data from compute_ratio_jla.py

Author: Sourav Das
Modified: 16 April 2025

```python
python3 eth_rel_plot.py <data_file_path>
```
e.g: 
`python3 eth_rel_plot.py ./data/JLA_0.41_1.03_0.72.txt`
`python3 eth_rel_plot.py ./data/JLA_0.41_1.03_0.72.txt --zmin 0.0 --zmax 1.3`
Saves plots in ./plots/ directory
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
    format='[%(levelname)s] %(message)s'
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
        tuple: (data_file_path: Path, bao_data_file_path: Path, zmin: float, zmax: float)
    """
    parser = argparse.ArgumentParser(prog=sys.argv[0])
    parser.add_argument('data_file', help='data file name')
    parser.add_argument(
        '--zmin', type=float, default=0.0, help='Minimum z value for plotting'
        )
    parser.add_argument(
        '--zmax', type=float, default=1.3, help='Maximum z value for plotting'
        )

    args = parser.parse_args()

    if args.zmin >= args.zmax:
        parser.error(
            f"Invalid range: zmin ({args.zmin}) must be less than zmax ({args.zmax})."
        )

    data_file_path = Path(args.data_file).resolve()
    bao_data_file_path = (
    "/".join(args.data_file.split('/')[:-1] 
             + ['BAO_' + args.data_file.split('/')[-1],])
    )
    bao_data_file_path = Path(bao_data_file_path).resolve()
    logger.info(f"SN Data file: {data_file_path}")
    logger.info(f"BAO Data file: {bao_data_file_path}")
    logger.info(f"Z range (plotting): [{args.zmin}, {args.zmax}]")

    return data_file_path, bao_data_file_path, args.zmin, args.zmax

def compute_ratio_of_ratios(dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err):
    """
    Convention: Always keep z_fixed in the denominator
    Pass in either floats or numpy array
    """
    err = np.sqrt((dL_ratio_err/dL_ratio)**2 + (dA_ratio_err/dA_ratio)**2)

    return dL_ratio/dA_ratio, err * dL_ratio/dA_ratio

def main():
    IMG_DIR = 'plots'
    DATA_FILE_PATH, BAO_DATA_FILE_PATH, ZMIN, ZMAX = parse_arguments()
    # print(f'File read: {DATA_FILE_PATH}')
    # print(f'File read: {BAO_DATA_FILE_PATH}')

    # Checking whether plot directory exist to save plots
    if not os.path.exists(IMG_DIR):
        os.makedirs(IMG_DIR)

    # Reading data to plot from file
    sn_df = pd.read_csv(DATA_FILE_PATH, sep=r'\s+', escapechar='#')
    bao_df = pd.read_csv(f'{BAO_DATA_FILE_PATH}', sep=r'\s+', escapechar='#')
    sn_df.columns = sn_df.columns.str.strip()
    bao_df.columns = bao_df.columns.str.strip()
    sn_dataset_file_name = DATA_FILE_PATH._str.split('/')[-1]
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

    z_arr = np.linspace(ZMIN, ZMAX)

    Rx_by_Rfixed, Rx_by_Rfixed_err = compute_ratio_of_ratios(
        dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err
        )
    print(Rx_by_Rfixed, Rx_by_Rfixed_err)

    plt.figure(figsize=(10, 8), dpi=500)
    # plotting the model line
    plt.plot(
        z_arr, ((1+z_arr)/(1+z_denominator[0]))**2, 
        label=r'$\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$'
        )

    for ii in range(dL_ratio.size):
        plt.errorbar(
            z_numerator[ii], Rx_by_Rfixed[ii],
            Rx_by_Rfixed_err[ii],
            fmt='.',
            label=rf'$\frac{{D_L(z_{ii+1})/D_L(z_{{\rm ref}})}}{{D_A(z_{ii+1})/D_A(z_{{\rm ref}})}}$',
            capsize=3
        )

    plt.title(rf'$z_{{\rm ref}}$: {z_denominator[0]}, {z_min_fit:.2f} to {z_max_fit:.2f}', fontsize=18)
    plt.xlabel(r'$z$', fontsize=18)
    plt.ylabel(r'$\frac{D_{L}(z)/D_{L}(z_{\rm ref})}{D_{A}(z)/D_{A}(z_{\rm ref})}$', fontsize=18)
    plt.legend(ncols=3, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.savefig(f'{IMG_DIR}/plot_model_{sn_dataset_file_name.removesuffix('.txt')}.png')

if __name__ == '__main__':
    main()
