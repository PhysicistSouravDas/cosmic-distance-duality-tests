"""
Compute ratio of distances. Uses dist_ratio_calc.compute_ratio_pairs

Author: Sourav Das
Modified: 12 June 2025

```python
python3 compute_ratio_desy.py <config_file_name> <zmin> <zmax> <zref(optional)>
```
e.g: `python3 compute_ratio_desy.py ../desy5_041_103/ 0.41 1.03`
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM

from dist_ratio_calc import compute_ratio_pairs
from jla_script import make_percentile, quadratic, col_extract

# constants
_H0 = 70.0
_Om0 = 0.3

# sn stuff (cobaya)
sn_data_file = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/'\
    +'eth/cobaya_packages/data/sn_data/DESY5/DES-SN5YR_HD.csv'
    # +'eth/cobaya_packages/data/sn_data/JLA/jla_lcparams.txt'
# sn_data = np.genfromtxt(sn_data_file)
sn_data = pd.read_csv(sn_data_file, sep=',')
sn_data = sn_data.rename(columns=str.lower)

z_arr = sn_data.zcmb
mu_arr = sn_data.mu
dmu_arr = sn_data.muerr_final
FIXED_INDX = 1  # indx wrt take ratio

# DESI BAO DR2 data path
BAO_DATA_PATH = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
BAO_COV_PATH = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'

bao_cov = np.loadtxt(BAO_COV_PATH)

bao_data_df = pd.read_csv(
    BAO_DATA_PATH, sep=' ', header=None, comment='#', 
    usecols=([0, 1, 2]), names=(['z_red', 'dist', 'disttype'])
    )

idx = (bao_data_df.disttype.values == 'DM_over_rs') & (bao_data_df.z_red.values < np.max(z_arr))
print(np.max(z_arr))
bao_data_df = bao_data_df[idx].reset_index(drop=True)
print(bao_data_df)

bao_cov = bao_cov[idx][:, idx]
bao_err = np.sqrt(np.diag(bao_cov))

# Take the z_red values from bao dataframe
zbao = bao_data_df.z_red.to_numpy()

# config11: z=0.41 to 0.80 (zref=0.605)
# config13: z=0.60 to 1.03 (zref=0.815)
# zmin and zmax here corresponds to the zbin where we want to do the fit
# command line args
config_file = Path(sys.argv[1]).resolve()
zmin = float(sys.argv[2])
zmax = float(sys.argv[3])
zref = float(sys.argv[4]) if len(sys.argv) > 4 else (zmin + zmax)/2.

print("Passed args:")
print(f"config_file: {config_file}/1.txt")
print(f"zmin, zmax, zref(passed/derived): {zmin}, {zmax}, {zref}")
print(f"Taking ratio w.r.t z_{FIXED_INDX}={zbao[FIXED_INDX]}")

def mu2DL(mu, in_Mpc=True):
    if in_Mpc: return 10**((mu - 25.)/5.)
    return 10**((mu + 5.)/5.)

def extract_dataset_name(sn_dataset_path: str) -> str:
    """
    Method to find which SN dataset from the dataset path.
    """
    dirs = np.array(sn_dataset_path.split('/'))
    reqd_idx = np.where(np.array(sn_dataset_path.split('/'))=='sn_data')
    return dirs[reqd_idx[0][0] + 1]

chain_path = f'{config_file}/1.txt'             
colnames = col_extract(chain_path)
chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
a_sn = chain_data['a_sn'].to_numpy()
b_sn = chain_data['b_sn'].to_numpy()
wts = chain_data['weight'].to_numpy()

# zref = (zmin + zmax)/2.
# z_arr = np.linspace(zmin, zmax) # won't use this, only calculate at zbao

curves = np.zeros((a_sn.size, zbao.size))

for ii in range(a_sn.size):
    curves[ii] = quadratic(zbao, a_sn[ii], b_sn[ii], zref)

percentile_arr = make_percentile(curves, weights=wts)

mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(H0=_H0, Om0=_Om0).luminosity_distance(zbao).value)

# Adding back fiducial cosmology to the residual
mu = percentile_arr[2] + mu_fid
# print(mu)
D_L = mu2DL(mu)
data_for_df = np.vstack((zbao, D_L)).T  # storing z and D_L in a df
# print(data_for_df)
sn_df = pd.DataFrame(data_for_df, columns=(['z_red', 'dist']))
err_sn = np.abs(mu2DL(percentile_arr[3]+mu_fid) - mu2DL(percentile_arr[1]+mu_fid))/2
z, dL_ratios, dL_ratios_err, dL_ratios_model = compute_ratio_pairs(sn_df, err_sn, mode='lum', fix_idx=FIXED_INDX)
_, dA_ratios, dA_ratios_err, dA_ratios_model = compute_ratio_pairs(bao_data_df, bao_cov, mode='ang', fix_idx=FIXED_INDX)
print(f"{z} # z")
print(f"{dL_ratios} # dL_ratios")
print(f"{dL_ratios_err} # dL_ratios_err")
print(f"{dL_ratios_model} # dL_ratios_model")
print(f"{dA_ratios} # dA_ratios")
print(f"{dA_ratios_err} # dA_ratios_err")
print(f"{dA_ratios_model} # dA_ratios_model")

# Writing data to a file
# Create code to save the file in a directory, e.g: ./data/
DATA_SAVE_PATH = 'data'
SN_DATASET = extract_dataset_name(sn_data_file)
DATA_SAVE_FILE = f'{SN_DATASET}_{zmin}_{zmax}_{zref}.txt'
data_header = 'z_numerator z_denominator dL_ratio dL_ratio_err dL_ratio_model'
# For corresponding BAO ratios
data_header_bao = 'z_numerator z_denominator dA_ratio dA_ratio_err dA_ratio_model'

z_numerator = zbao[zbao != zbao[FIXED_INDX]]
z_denom = 0.0*z_numerator
z_denom[:] = zbao[FIXED_INDX]

if not os.path.exists(DATA_SAVE_PATH): 
    os.makedirs(DATA_SAVE_PATH)

data_to_save = np.column_stack((
    z_numerator, z_denom, dL_ratios, dL_ratios_err, dL_ratios_model 
    ))
bao_data_to_save = np.column_stack((
    z_numerator, z_denom, dA_ratios, dA_ratios_err, dA_ratios_model
))
np.savetxt(
    f'{DATA_SAVE_PATH}/{DATA_SAVE_FILE}', data_to_save, header=data_header,
    comments='# ',
    )
np.savetxt(
    f'{DATA_SAVE_PATH}/BAO_{DATA_SAVE_FILE}', 
    bao_data_to_save, header=data_header_bao,
    comments='# ',
    )
print(f'Data saved to {DATA_SAVE_PATH}/{DATA_SAVE_FILE}')
print(f'Corresponding BAO data saved to', \
      f'{DATA_SAVE_PATH}/BAO_{DATA_SAVE_FILE}')
