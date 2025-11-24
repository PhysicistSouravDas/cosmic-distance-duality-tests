"""
Script to create a 3-panel stacked plot showing:
    - Panel 1 (top): Ratio of ratios
    - Panel 2 (middle): Residual (mu - mu_fid)
    - Panel 3 (bottom): Distance modulus mu with SN data points

Usage::

    python3 plot_3panel.py --chain-dir CHAIN_DIR --zmin ZMIN --zmax ZMAX
        --data-dir DATA_DIR --sn-dataset SN_DATASET [--outdir OUTDIR] [--show]

Example::

    python3 plot_3panel.py --chain-dir config14_chain --zmin 0.41 --zmax 1.03
        --data-dir data2  --sn-dataset JLA --outdir production_plots --show

Author: Sourav Das
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from pathlib import Path
import yaml

# local imports
# TODO: Move helper functions to utils.py
from jla_script import col_extract, quadratic, make_percentile
from eth_rel_plot import compute_ratio_of_ratios

# Cosmo params
_H0 = 100  # km/s/Mpc
_Om0 = 0.3  # matter density

def parse_arguments():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description="Create 3-panel plot: ratio, residual, mu")
    parser.add_argument("--chain-dir", required=True, help="Path to chain directory")
    parser.add_argument("--zmin", type=float, required=True, help="Min redshift")
    parser.add_argument("--zmax", type=float, required=True, help="Max redshift")
    parser.add_argument("--data-dir", required=True, help="Directory containing ratio data files")
    parser.add_argument("--sn-dataset", required=True, help="SN dataset name (e.g, JLA)")
    parser.add_argument("--outdir", default="production_plots", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")

    return parser.parse_args()

def main():
    args = parse_arguments()

    with open('config/sn_paths.yaml', 'r') as f:
        # taking corresponding SN data path from YAML file
        config = yaml.safe_load(f)

    sn_path = os.path.join(config['base_path'], config['datasets'][args.sn_dataset]['file'])

    # Create output dir
    os.makedirs(args.outdir, exist_ok=True)

    chain_path = os.path.join(args.chain_dir, '1.txt')
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    a_sn = chain_data['a_sn'].to_numpy()
    b_sn = chain_data['b_sn'].to_numpy()
    wts = chain_data['weight'].to_numpy()

    # Compute zref and create z array
    zref = (args.zmin + args.zmax) / 2.0
    z_arr = np.linspace(args.zmin, args.zmax, 100)

    # Compute residual curves from chain
    curves = np.zeros((a_sn.size, z_arr.size))
    for ii in range(a_sn.size):
        curves[ii] = quadratic(z_arr, a_sn[ii], b_sn[ii], zref)

    percentile_arr = make_percentile(curves, weights=wts)

    # model universe
    mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(z_arr).value)

    # Load ratio data
    sn_data_file = Path(args.data_dir) / f"{args.sn_dataset}_{args.zmin:.2f}_{args.zmax:.2f}_{zref:.2f}.txt"
    bao_data_file = Path(args.data_dir) / f"BAO_{args.sn_dataset}_{args.zmin:.2f}_{args.zmax:.2f}_{zref:.2f}.txt"

    sn_df = pd.read_csv(sn_data_file, sep=r'\s+', escapechar='#')
    bao_df = pd.read_csv(bao_data_file, sep=r'\s+', escapechar='#')

    # Clean column names
    sn_df.columns = sn_df.columns.str.strip()
    bao_df.columns = bao_df.columns.str.strip()

    # Extract ratio data
    print(sn_df.columns)
    print(bao_df.columns)
    z_numerator = sn_df.z_numerator.to_numpy()
    z_denominator = sn_df.z_denominator.to_numpy()
    dL_ratio = sn_df.dL_ratio.to_numpy()
    dL_ratio_err = sn_df.dL_ratio_err.to_numpy()
    dA_ratio = bao_df.dA_ratio.to_numpy()
    dA_ratio_err = bao_df.dA_ratio_err.to_numpy()

    Rx_by_Rfixed, Rx_by_Rfixed_err = compute_ratio_of_ratios(
        dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err
    )

    # load SN observational data
    sn_obs_data = np.genfromtxt(sn_path)
    z_obs = sn_obs_data[:, 1]
    m_obs = sn_obs_data[:, 4]
    dm_obs = sn_obs_data[:, 5]

    # Filter SN data to z-range
    mask = (z_obs >= args.zmin) & (z_obs <= args.zmax)
    z_obs_filtered = z_obs[mask]
    m_obs_filtered = m_obs[mask]
    dm_obs_filtered = dm_obs[mask]

    # Create figure with 3 panels
    fig, axes = plt.subplots(3, 1,  dpi=300, sharex=True)
    fig.subplots_adjust(hspace=0.05)

    # Color scheme
    color_1sigma = '#fcba03'
    color_2sigma = '#fc4103'

    # panel 1: ratio plot
    ax1 = axes[0]

    # Plot theoretical curve
    ax1.plot(
        z_arr,
        ((1+z_arr)/(1+z_denominator[0]))**2,
        'k-',
        label=r'$\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$',
        linewidth=1.5
    )

    # Plot ratio data points
    ax1.errorbar(
        z_numerator,
        Rx_by_Rfixed,
        Rx_by_Rfixed_err,
        fmt='.',
        color='darkblue',
        label=f'{args.sn_dataset}',
        capsize=3,
        markersize=6
    )

    ax1.set_ylabel(r'$\mathcal{R}(z, z_{\rm ref})$', fontsize=16)
    ax1.legend(fontsize=12, loc='best')
    ax1.tick_params(labelsize=13)
    # ax1.grid(alpha=0.3)

    # panel 2: residual
    ax2 = axes[1]

    ax2.fill_between(z_arr, percentile_arr[1], percentile_arr[3],
                     color=color_1sigma, alpha=0.7, label=r'$1\sigma$')
    ax2.fill_between(z_arr, percentile_arr[0], percentile_arr[4],
                     color=color_2sigma, alpha=0.5, label=r'$2\sigma$')
    ax2.plot(z_arr, percentile_arr[2], 'k-', linewidth=1.5)
    ax2.axhline(0, color='gray', linestyle='--', linewidth=1)

    ax2.set_ylabel(r'$\mu - \mu_{\rm fid}$', fontsize=16)
    ax2.legend(fontsize=12, loc='upper left')
    ax2.tick_params(labelsize=13)
    # ax2.grid(alpha=0.3)

    # panel 3: distance modulus
    ax3 = axes[2]

    # Plot model bands
    ax3.fill_between(z_arr, percentile_arr[1] + mu_fid, percentile_arr[3] + mu_fid,
                     color=color_1sigma, alpha=0.7,)# label=r'$1\sigma$')
    ax3.fill_between(z_arr, percentile_arr[0] + mu_fid, percentile_arr[4] + mu_fid,
                     color=color_2sigma, alpha=0.5,)# label=r'$2\sigma$')
    ax3.plot(z_arr, percentile_arr[2] + mu_fid, 'k-', linewidth=1.5)

    idx = np.argsort(z_obs_filtered)
    mu = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(z_obs_filtered[idx]).value)
    M = np.mean(m_obs_filtered[idx] - mu)
    print(M)

    # Overlay SN data points
    ax3.errorbar(
        z_obs_filtered,
        m_obs_filtered-M,
        dm_obs_filtered,
        fmt='.',
        color='darkred',
        alpha=0.6,
        markersize=3,
        elinewidth=0.5,
        capsize=1,
        label='SNe data'
    )

    ax3.set_xlabel(r'$z$', fontsize=16)
    ax3.set_ylabel(r'$\mu$', fontsize=16)
    ax3.legend(fontsize=12, loc='upper left')
    ax3.tick_params(labelsize=13)
    # ax3.grid(alpha=0.3)

    # Overall title
    fig.suptitle(
        rf'{args.sn_dataset}: $\Omega_{{m}}={_Om0}$, $H_{{0}}={_H0}$ km s$^{{-1}}$ Mpc$^{{-1}}$, $z_{{\rm ref}}={zref:.2f}$',
        fontsize=14,
        y=0.995
    )

    # Save figure
    output_filename = f"{args.outdir}/3panel_{args.sn_dataset}_{args.zmin:.2f}_{args.zmax:.2f}.png"
    plt.savefig(output_filename, bbox_inches='tight')
    print(f"Plot saved: {output_filename}")

    if args.show:
        plt.show()

    plt.close()

if __name__ == '__main__':
    main()
