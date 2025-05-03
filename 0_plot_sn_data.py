"""
Written by Sourav Das
Date: 23 March 2025

This script plots the SN data (magnitude vs redshift),
plots the residual of the data assuming fiducial cosmology,
and prints the minimum and maximum values of redshift.

Run `python3 0_plot_sn_data.py <sn_dataset_file_name>`
e.g: 
`python3 0_plot_sn_data.py Pantheon/lcparam_full_long_zhel.txt`
`python3 0_plot_sn_data.py JLA/jla_lcparams.txt`

Note: The script doesn't work with PantheonPlus, DESY5.
It works with JLA, Pantheon, Union3.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

SN_PATH = ('/Users/physicistsouravdas/Public/Dev/Grad_school_project2/'
                 'eth/cobaya_packages/data/sn_data')
SN_DATASET_FILE = 'Pantheon/lcparam_full_long_zhel.txt'
if sys.argv[1:]: SN_DATASET_FILE = sys.argv[1]
SN_DATASET_NAME = SN_DATASET_FILE.split('/')[0]

IMG_PATH = 'plots'  # add code to check existence of this dir

df = pd.read_csv(f'{SN_PATH}/{SN_DATASET_FILE}', sep=' ')
zmin, zmax = np.min(df.zcmb), np.max(df.zcmb)
print(f"zcmb(min), zcmb(max): {zmin}, {zmax}")

# Defining a model universe
universe = FlatLambdaCDM(Om0=0.3, H0=100)
# zarr = np.linspace(zmin, zmax)
zred = df.zcmb.to_numpy()
idx = np.argsort(zred)

mu_model = 5*np.log10(universe.luminosity_distance(zred[idx]).value) + 25

# mu and m_B are offset by M, so, dealing with that by averaging out 
# the differences in mu and m_B at each z; mu = m_B - M
M = np.mean(df.mb[idx] - mu_model)
print(f"Computed M: {M}")

# Plotting Pantheon SN data
plt.figure(figsize=(6.4, 4.8), dpi=300)
plt.errorbar(df.zcmb, df.mb, xerr=np.abs(df.dz), yerr=df.dmb, fmt='.',
                ecolor='lightgray', elinewidth=2, capsize=5)
plt.xlabel(r"$z_{\rm CMB}$")
plt.ylabel(r"$m_{B}$")
plt.title(f"{SN_DATASET_NAME} SN data")
plt.savefig(f'{IMG_PATH}/{SN_DATASET_NAME}_mb_vs_z.png')
print(f'Plot saved to {IMG_PATH}/{SN_DATASET_NAME}_mb_vs_z.png')
# plt.show()

# Plotting residuals (data - model) in the second subplot
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(6, 8), dpi=300)
axs[0].errorbar(df.zcmb, df.mb - M, xerr=np.abs(df.dz), yerr=df.dmb, fmt='.',
                ecolor='lightgray', elinewidth=2, capsize=5)
axs[0].plot(zred[idx], mu_model, label=
         r'Fiducial model ($\Omega_m=0.3$, $H_0=100$)')
# axs[0].set_xlabel(r"$z_{\rm CMB}$")
axs[0].set_ylabel(r"$\mu$")
axs[0].legend()

axs[1].scatter(zred[idx], (df.mb[idx] - M) - mu_model, s=1)
axs[1].axhline(np.mean((df.mb[idx] - M) - mu_model), xmin=zmin, xmax=zmax,
               label='Mean Residual', ls='--', lw=1, c='k')
axs[1].set_xlabel(r"$z_{\rm CMB}$")
axs[1].set_ylabel("Residuals")
axs[1].legend()
plt.tight_layout()
plt.savefig(f'{IMG_PATH}/{SN_DATASET_NAME}_residuals_vs_z.png')
print(f'Residual plot saved to {IMG_PATH}/{SN_DATASET_NAME}_residuals_vs_z.png')
# plt.show()
