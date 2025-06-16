# change the dataset and exclude data with large 
# only for DESY5 data

import pandas as pd
import numpy as np
import os
import shutil

root_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/sn_data'
DATA_CSV    = f'{root_path}/DESY5/DES-SN5YR_HD.csv'
COV_SYS     = f'{root_path}/DESY5/covsys_000.txt'
CONFIG_IN   = f'{root_path}/DESY5/config.dataset'
OUT_DIR     = f'{root_path}/DESY5_filtered'
OUT_CSV     = os.path.join(OUT_DIR, 'DES-SN5YR_HD.csv')
OUT_COV     = os.path.join(OUT_DIR, 'covsys_000.txt')
OUT_CONFIG  = os.path.join(OUT_DIR, 'config.dataset')

df = pd.read_csv(DATA_CSV, sep=',')

mask = df['MUERR_FINAL'] <= 1.0
print(f"Dropping {len(df) - mask.sum()} of {len(df)} SNe with MUERR_FINAL > 1")

df_filt = df[mask].reset_index(drop=True)

cov_flat = np.loadtxt(COV_SYS)  # 1D cov mat
N = int(cov_flat[0])
cov = cov_flat[1:].reshape((N, N))

# compute the indices we kept (in the original order)
keep_idx = np.where(mask.values)[0]

cov_filt = cov[np.ix_(keep_idx, keep_idx)]

os.makedirs(OUT_DIR, exist_ok=True)
df_filt.to_csv(OUT_CSV, index=False)
np.savetxt(OUT_COV, cov_filt, fmt='%.6e')

shutil.copy(CONFIG_IN, OUT_CONFIG)

print(f"Filtered catalog: {OUT_CSV}")
print(f"Filtered covariance: {OUT_COV}")
