"""
Example run:
`python3 jla_script.py config11_chains 0.41 0.80`
`python3 jla_script.py config13_chains 0.60 1.03`
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from astropy.io import ascii
import sys
import argparse
import os

sn_data = np.genfromtxt(
    '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/sn_data/JLA/jla_lcparams.txt'
)

z_arr = sn_data[:, 1]
m_arr = sn_data[:, 4]
dm_arr = sn_data[:, 5]

def col_extract(fname):
    """
    Extracts column names from a file's comment header, and return as list
    """
    f = open(fname)
    line = f.readline()
    f.close()
    line = line.split()[1:]
    return line

def quadratic(z, a, b, zref):
    return a*(z-zref)**2 + b*(z-zref)

def make_percentile(curves, quantiles=[2.5, 16, 50, 84, 97.5], weights=None):
    res_at_z = curves.T
    percentile_arr = np.percentile(res_at_z, quantiles, axis=1)
    if weights.any():
        percentile_arr = np.percentile(res_at_z, quantiles, axis=1, weights=weights, method='inverted_cdf')

    return percentile_arr

def plot_residual(z, percentile_arr, color_list, img_path, best_fit=True, plt_title='', plt_show=False):
    plt.fill_between(z, percentile_arr[1], percentile_arr[3], color=color_list[0], label=r'$1\sigma$')
    plt.fill_between(z, percentile_arr[0], percentile_arr[4], color=color_list[1], label=r'$2\sigma$', alpha=0.5)
    if best_fit: plt.plot(z_arr, percentile_arr[2])
    plt.xlabel('z')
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

if __name__ == '__main__':
    # config11: z=0.41 to 0.80 (zref=0.605)
    # config13: z=0.60 to 1.03 (zref=0.815)
    # command line args
    config_file = sys.argv[1]
    zmin = float(sys.argv[2])
    zmax = float(sys.argv[3])

    chain_path = f'../{config_file}/1.txt'             
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    a_sn = chain_data['a_sn'].to_numpy()
    b_sn = chain_data['b_sn'].to_numpy()
    wts = chain_data['weight'].to_numpy()

    zref = (zmin + zmax)/2.
    z_arr = np.linspace(zmin, zmax)

    curves = np.zeros((a_sn.size, z_arr.size))

    for ii in range(a_sn.size):
        curves[ii] = quadratic(z_arr, a_sn[ii], b_sn[ii], zref)

    percentile_arr = make_percentile(curves, weights=wts)
    plt.figure(figsize=(9, 7), dpi=150)  # custom figure size
    plot_residual(
        z_arr, 
        percentile_arr, 
        color_list=['#fcba03', '#fc4103'], 
        img_path=f'production_plots/res_{config_file}_{zmin:.2f}_{zmax:.2f}.png',
        plt_title=rf'$\Omega_{{m}}=0.3$, $H_{{0}}=100$, zref={zref}',
        plt_show=True
        )

    # # model universe
    # mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(z_arr).value)

    # plot_mu(
    #     z_arr, 
    #     percentile_arr,
    #     mu_fid=mu_fid, 
    #     color_list=['#fcba03', '#fc4103'], 
    #     img_path=f'images/mu_{config_file}_{zmin:.2f}_{zmax:.2f}.png',
    #     plt_title=r'$\Omega_{m}=0.3$, $H_{0}=100$',
    #     plt_show=True
    #     )

    # for i in range(len(a_sn)):
    # plt.fill_between(z_arr, percentile_arr[0], percentile_arr[4], color='#fc4103')
    # plt.fill_between(z_arr, percentile_arr[1], percentile_arr[3], color='#fcba03')
    # plt.plot(z_arr, percentile_arr[2])
        # plt.plot(z_arr, quadratic(z_arr, a_sn[i], b_sn[i], zref))

    # plt.savefig(f'images/res_{config_file}_{zmin:.2f}_{zmax:.2f}.png')
    # plt.show()



