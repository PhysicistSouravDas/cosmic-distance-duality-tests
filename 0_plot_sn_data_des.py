"""
Written by Sourav Das
Date: 12 June 2025

This script plots the SN data (magnitude vs redshift),
plots the residual of the data assuming fiducial cosmology,
and prints the minimum and maximum values of redshift.

#### Specially created file for DESY5 SN data

Run `python3 0_plot_sn_data_des.py #<sn_dataset_file_name>`
e.g: 
`python3 0_plot_sn_data_des.py #DESY5/lcparam_full_long_zhel.txt`

Note: The script only works with DESY5.
"""

# import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

# constants
_H0 = 70.0
_Om0 = 0.3

SN_PATH = ('/Users/physicistsouravdas/Public/Dev/Grad_school_project2/'
                 'eth/cobaya_packages/data/sn_data')
SN_DATASET_FILE = 'DESY5/DES-SN5YR_HD.csv'
# if sys.argv[1:]: SN_DATASET_FILE = sys.argv[1]
SN_DATASET_NAME = SN_DATASET_FILE.split('/')[0]

IMG_PATH = 'plots'  # add code to check existence of this dir

df = pd.read_csv(f'{SN_PATH}/{SN_DATASET_FILE}', sep=',')
df = df.rename(columns=str.lower)  # lowering the case of colnames
zmin, zmax = np.min(df.zcmb), np.max(df.zcmb)
print(f"zcmb(min), zcmb(max): {zmin}, {zmax}")

# Defining a model universe
universe = FlatLambdaCDM(Om0=_Om0, H0=_H0)
# zarr = np.linspace(zmin, zmax)
zred = df.zcmb.to_numpy()
idx = np.argsort(zred)

mu_model = 5*np.log10(universe.luminosity_distance(zred[idx]).value) + 25

# # mu and m_B are offset by M, so, dealing with that by averaging out 
# # the differences in mu and m_B at each z; mu = m_B - M
# M = np.mean(df.mb[idx] - mu_model)
# print(f"Computed M: {M}")

# Plotting DESY5 SN data
plt.figure(figsize=(6.4, 4.8), dpi=300)
plt.errorbar(df.zcmb[idx], df.mu[idx], yerr=df.muerr_final[idx], fmt='.',
                ecolor='lightgray', elinewidth=2, capsize=5)
plt.xlabel(r"$z_{\rm CMB}$")
plt.ylabel(r"$\mu$")
plt.title(f"{SN_DATASET_NAME} SN data")
plt.savefig(f'{IMG_PATH}/{SN_DATASET_NAME}_mu_vs_z.png')
print(f'Plot saved to {IMG_PATH}/{SN_DATASET_NAME}_mu_vs_z.png')
# plt.show()

# Plotting residuals (data - model) in the second subplot
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(6, 8), dpi=300)
axs[0].errorbar(df.zcmb, df.mu, yerr=df.muerr_final, fmt='.',
                ecolor='lightgray', elinewidth=2, capsize=5)
axs[0].plot(zred[idx], mu_model, label=
         fr'Fiducial model ($\Omega_m={_Om0}$, $H_0={_H0}$)')
# axs[0].set_xlabel(r"$z_{\rm CMB}$")
axs[0].set_ylabel(r"$\mu$")
axs[0].legend()

axs[1].scatter(zred[idx], df.mu[idx] - mu_model, s=1)
axs[1].axhline(np.mean(df.mu[idx] - mu_model), xmin=zmin, xmax=zmax,
               label='Mean Residual', ls='--', lw=1, c='k')
axs[1].set_xlabel(r"$z_{\rm CMB}$")
axs[1].set_ylabel("Residuals")
axs[1].legend()
plt.tight_layout()
plt.savefig(f'{IMG_PATH}/{SN_DATASET_NAME}_residuals_vs_z.png')
print(f'Residual plot saved to {IMG_PATH}/{SN_DATASET_NAME}_residuals_vs_z.png')
# plt.show()
