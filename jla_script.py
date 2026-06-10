"""
Functions to compute percentiles, extract colnames from cobaya chains,
plot distance modulus (mu) and the residuals.

This script can be run as follows to plot residuals/distance modulus::

    python3 jla_script.py --chain-dir ../config14_chains --sn-dataset JLA
        --zmin 0.41 --zmax 1.03 --outdir production_plots --show

Plot saved at production_plots/res_config14_chains_0.41_1.03.png

The acceptable options for --sn-dataset are among the following:
    - JLA
    - Pantheon
    - PantheonPlus
    - DESY5

The legacy (old) way to run is like following::

    python3 jla_script.py config11_chains 0.41 0.80
    python3 jla_script.py config13_chains 0.60 1.03

Author: Sourav Das
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
import argparse
import os
import yaml
import logging


def col_extract(fname):
    """
    Extracts column names from a file's comment header, and return as list
    """
    f = open(fname)
    line = f.readline()
    f.close()
    line = line.split()[1:]
    return line

def load_sn_data(file_path, dataset_name):
    """
    Load SNe data based on dataset format.
    Works for JLA, Pantheon, PantheonPlus, Union3 and DESY5.
    Returns: z_arr, m_arr, dm_arr
    Note that for DESY5, m_arr and dm_arr are for mu.
    """
    if dataset_name in ['JLA', 'Pantheon', 'Union3']:
        # Standard text format: z, ..., m, dm, ...
        data = np.genfromtxt(file_path)
        z_arr = data[:, 1]
        m_arr = data[:, 4]
        dm_arr = data[:, 5]

    elif dataset_name == 'DESY5':
        # CSV format: zcmb, mu, muerr_final
        df = pd.read_csv(file_path, sep=',')
        df.columns = df.columns.str.lower()
        z_arr = df['zcmb'].values
        m_arr = df['mu'].values
        dm_arr = df['muerr_final'].values

    elif dataset_name == 'DES-Dovekie':
        # CSV format: zHD, MU, MUERR, MUERR_VPEC, MUERR_SYS
        df = pd.read_csv(file_path, sep=',')
        df.columns = df.columns.str.lower()
        z_arr = df['zhd'].values
        m_arr = df['mu'].values
        dm_arr = np.sqrt(df['muerr']**2 + df['muerr_vpec']**2 + df['muerr_sys']**2).values

    elif dataset_name == 'PantheonPlus':
        # Header-based text: zhd, m_b_corr, m_b_corr_err_diag
        df = pd.read_csv(file_path, sep=r'\s+', comment='#')
        df.columns = df.columns.str.lower()
        z_arr = df['zhd'].values
        m_arr = df['m_b_corr'].values
        dm_arr = df['m_b_corr_err_diag'].values

    else:
        raise ValueError(f"Unknown data format for dataset: {dataset_name}")

    return z_arr, m_arr, dm_arr

def quadratic(z, a, b, zref):
    return a*(z-zref)**2 + b*(z-zref)

def cubic(z, a, b, c, zref):
    return a*(z-zref)**3 + b*(z-zref)**2 + c*(z-zref)

def make_percentile(curves, quantiles=[2.5, 16, 50, 84, 97.5], weights=None):
    res_at_z = curves.T
    percentile_arr = np.percentile(res_at_z, quantiles, axis=1)
    if weights.any():
        percentile_arr = np.percentile(res_at_z, quantiles, axis=1, weights=weights, method='inverted_cdf')

    return percentile_arr

def plot_residual(z, percentile_arr, color_list, img_path, best_fit=True, plt_title='', plt_show=False):
    plt.fill_between(z, percentile_arr[1], percentile_arr[3], color=color_list[0], label=r'$1\sigma$')
    plt.fill_between(z, percentile_arr[0], percentile_arr[4], color=color_list[1], label=r'$2\sigma$', alpha=0.5)
    if best_fit: plt.plot(z, percentile_arr[2])
    plt.xlabel(r'$z$')
    plt.ylabel(r'$\mu - \mu_{\rm fid}$')
    if plt.title: plt.title(plt_title)
    plt.legend()
    plt.savefig(img_path)
    if plt_show: plt.show()
    return

def plot_mu(z, percentile_arr, mu_fid, color_list, img_path, best_fit=True, plt_title='', plt_show=False):
    plt.fill_between(z, percentile_arr[1] + mu_fid, percentile_arr[3] + mu_fid, color=color_list[0], label=r'$1\sigma$')
    plt.fill_between(z, percentile_arr[0] + mu_fid, percentile_arr[4] + mu_fid, color=color_list[1], label=r'$2\sigma$', alpha=0.5)
    if best_fit: plt.plot(z, percentile_arr[2] + mu_fid)
    plt.xlabel(r'$z$')
    plt.ylabel(r'$\mu$')
    if plt.title: plt.title(plt_title)
    plt.legend()
    plt.savefig(img_path)
    if plt_show: plt.show()
    return
# plt.errorbar(z_arr, m_arr, dm_arr, fmt='.')
# plt.show()

def parse_arguments():
    """
    Parse args using argparse.ArgumentParser

    Returns ArgumentParser object
    """
    parser = argparse.ArgumentParser(description="Plot chain percentiles for SN fits")
    parser.add_argument(
        "--chain-dir", dest="chain_dir", required=True,
        help="path to chain directory (e.g, config14_chains)"
    )
    parser.add_argument("--sn-dataset", required=True, help="SN dataset e.g, JLA")
    parser.add_argument("--zmin", type=float, required=True, help="min z for this chain")
    parser.add_argument("--zmax", type=float, required=True, help="max z for this chain")
    parser.add_argument("--outdir", default="production_plots", help="output dir to save plots")
    parser.add_argument("--h0", type=float, default=100.0, help="H0 for fiducial model (default: 100)")
    parser.add_argument("--show", action="store_true", help="shw plots interactively")

    return parser.parse_args()


if __name__ == '__main__':
    # logging config
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(message)s',
    )
    logger = logging.getLogger(__name__)
    # Suppress Matplotlib INFO logs
    logging.getLogger('matplotlib').setLevel(logging.WARNING)

    # config11: z=0.41 to 0.80 (zref=0.605)
    # config13: z=0.60 to 1.03 (zref=0.815)
    # command line args
    args = parse_arguments()
    config_file = args.chain_dir
    sn_dataset = args.sn_dataset
    zmin = args.zmin
    zmax = args.zmax
    outdir = args.outdir
    show_plots = args.show

    with open('config/sn_paths.yaml', 'r') as f:
        # taking corresponding SN data path from YAML file
        config = yaml.safe_load(f)

    sn_path = os.path.join(config['base_path'], config['datasets'][sn_dataset]['file'])
    z_arr, m_arr, dm_arr = load_sn_data(sn_path, sn_dataset)

    # params
    _H0 = args.h0   # km/s/Mpc
    _Om0 = 0.3  # matter density

    os.makedirs(outdir, exist_ok=True)

    chain_path = f'{config_file}/1.txt'
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    a_sn = chain_data['a_sn'].to_numpy()
    b_sn = chain_data['b_sn'].to_numpy()
    wts = chain_data['weight'].to_numpy()

    zref = (zmin + zmax)/2.
    z_arr = np.linspace(zmin, zmax)

    curves = np.zeros((a_sn.size, z_arr.size))

    # some logging for diagnostics
    logger.info(f"H0: {_H0} km/s/Mpc")
    logger.info(f"Om0: {_Om0}")
    logger.info(f"SN Dataset: {sn_dataset}; from {sn_path}")
    logger.info(f"z_ref: {zref}")
    logger.info(f"Chain read: {chain_path}")
    # debugging not yet implemented
    logger.debug(f"z_arr: {z_arr}")
    logger.debug(f"m_arr: {m_arr}")
    logger.debug(f"dm_arr: {dm_arr}")

    if 'c_sn' in chain_data.columns:
        c_sn = chain_data['c_sn'].to_numpy()
        for ii in range(a_sn.size):
            curves[ii] = cubic(z_arr, a_sn[ii], b_sn[ii], c_sn[ii], zref)
    else:
        for ii in range(a_sn.size):
            curves[ii] = quadratic(z_arr, a_sn[ii], b_sn[ii], zref)

    percentile_arr = make_percentile(curves, weights=wts)
    # plt.figure(figsize=(9, 7), dpi=150)  # custom figure size
    plt.figure(dpi=300)  # custom figure size
    plot_residual(
        z_arr,
        percentile_arr,
        color_list=['#fcba03', '#fc4103'],
        img_path=f'{outdir}/res_{os.path.basename(config_file)}_{zmin:.2f}_{zmax:.2f}.png',
        plt_title=rf'$\Omega_{{m}}={_Om0}$, $H_{{0}}={_H0}$ km s$^{{-1}}$ Mpc$^{{-1}}$, $z_{{\rm ref}}=${zref}',
        plt_show=show_plots
    )

    # model universe
    mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(_H0, _Om0).luminosity_distance(z_arr).value)

    plt.figure(dpi=300) 
    plot_mu(
        z_arr,
        percentile_arr,
        mu_fid=mu_fid,
        color_list=['#fcba03', '#fc4103'],
        img_path=f'{outdir}/mu_{os.path.basename(config_file)}_{zmin:.2f}_{zmax:.2f}.png',
        plt_title=rf'$\Omega_{{m}}={_Om0}$, $H_{{0}}={_H0}$ km s$^{{-1}}$ Mpc$^{{-1}}$, $z_{{\rm ref}}=${zref}',
        plt_show=show_plots
    )

    logger.info(f"Residual plot saved to {outdir}/res_{os.path.basename(config_file)}_{zmin:.2f}_{zmax:.2f}.png")
    logger.info(f"Distance modulus plot saved to {outdir}/mu_{os.path.basename(config_file)}_{zmin:.2f}_{zmax:.2f}.png")

    # legacy code to plot each sample of the chain
    # for i in range(len(a_sn)):
      # plt.plot(z_arr, quadratic(z_arr, a_sn[i], b_sn[i], zref))

