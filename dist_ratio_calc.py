"""
Methods to compute ratio of lum dists or ang dia dist

Methods:
    - calc_dA_ratio
    - calc_dL_ratio
    - compute_ratio_pairs

Author: Sourav Das
Date: January 2025, Modified 8 April 2025
"""

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

def calc_dA_ratio(DM1, DM2, DM1_err, DM2_err, z1, z2):
    """
    compute ratio of DA and error in the ratio, using DM.
    Returns dA(z2)/dA(z1) and corresponding error.
    """
    dA_ratio = DM2/DM1
    dA_ratio = dA_ratio * (1+z1)/(1+z2)
    dA_ratio_err = np.sqrt((DM2_err/DM2)**2 + (DM1_err/DM1)**2)

    return dA_ratio, dA_ratio_err * dA_ratio

def calc_dL_ratio(DL1, DL2, DL1_err, DL2_err, z1, z2):
    """
    compute ratio of DL and error.
    Returns dL(z2)/dL(z1) and corresponding error.
    """
    dL_ratio = DL2/DL1
    dL_ratio_err = np.sqrt((DL2_err/DL2)**2 + (DL1_err/DL1)**2)

    return dL_ratio, dL_ratio_err * dL_ratio

def compute_ratio_pairs(df, cov, cols=['z_red', 'dist'], mode='ang', fix_idx=None):
    """
    Compute all distance ratio pairs if `fix_idx=None`
    Input:
        df: dataframe object containing z, distances
        cov: covariance matrix
        cols: col names for redshift and distance in df (default: 'z_red', 'dist')
        mode: 'ang' for DA and 'lum' for DL
        fix_idx (int): Take all ratios wrt a z[fix_idx] (default: None)
        Returns array of z, dist_ratios, dist_ratios_error and dist_ratios_model
    """
    if mode == 'ang':
        err = np.sqrt(np.diag(cov))
    else:
        err = cov

    # model expectations
    my_model = FlatLambdaCDM(100, Om0=0.3)
    
    z_red, dist = cols[0], cols[1]

    dA_ratios = np.zeros(df[z_red].values.size*(df[z_red].values.size-1)//2)
    dA_ratios_err = dA_ratios*0.0
    dA_ratios_model = dA_ratios*0.0
    fill = 0

    if fix_idx:
        dA_ratios = np.zeros(df[z_red].values.size - 1)
        dA_ratios_err = dA_ratios*0.0
        dA_ratios_model = dA_ratios*0.0

        for ii in range(df[z_red].values.size):
            if ii==fix_idx:
                # don't take ratio wrt fixed z itself
                continue
            if mode.lower() == 'ang':
                dA_ratios[fill], dA_ratios_err[fill] = calc_dA_ratio(
                    df[dist].values[fix_idx],
                    df[dist].values[ii],
                    err[fix_idx], err[ii],
                    df[z_red].values[fix_idx], df[z_red].values[ii]
                )
                dA_ratios_model[fill] = my_model.angular_diameter_distance(df[z_red].values[ii])/my_model.angular_diameter_distance(df[z_red].values[fix_idx])
            elif mode.lower() == 'lum':
                dA_ratios[fill], dA_ratios_err[fill] = calc_dL_ratio(
                    df[dist].values[fix_idx],
                    df[dist].values[ii],
                    err[fix_idx], err[ii],
                    df[z_red].values[fix_idx], df[z_red].values[ii]
                )
                dA_ratios_model[fill] = my_model.luminosity_distance(df[z_red].values[ii])/my_model.luminosity_distance(df[z_red].values[fix_idx])
            else: raise ValueError
            fill += 1
    else:
        for ii in range(df[z_red].values.size):
            for jj in range(ii+1, df[z_red].values.size):
                if mode.lower() == 'ang':
                    dA_ratios[fill], dA_ratios_err[fill] = calc_dA_ratio(
                        df[dist].values[ii],
                        df[dist].values[jj],
                        err[ii], err[jj],
                        df[z_red].values[ii], df[z_red].values[jj]
                    )
                    dA_ratios_model[fill] = my_model.angular_diameter_distance(df[z_red].values[jj])/my_model.angular_diameter_distance(df[z_red].values[ii])
                elif mode.lower() == 'lum':
                    dA_ratios[fill], dA_ratios_err[fill] = calc_dL_ratio(
                        df[dist].values[ii],
                        df[dist].values[jj],
                        err[ii], err[jj],
                        df[z_red].values[ii], df[z_red].values[jj]
                    )
                    dA_ratios_model[fill] = my_model.luminosity_distance(df[z_red].values[jj])/my_model.luminosity_distance(df[z_red].values[ii])
                else: raise ValueError
                fill += 1

    return df[z_red].to_numpy(), dA_ratios, dA_ratios_err, dA_ratios_model

if __name__ == '__main__':
    # reading DESI BAO data
    # bao_data_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_2024_gaussian_bao_ALL_GCcomb_mean.txt'
    # bao_cov_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_2024_gaussian_bao_ALL_GCcomb_cov.txt'
    # DESI DR2 data
    bao_data_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
    bao_cov_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'

    # bao data = np.genfromtxt(bao_data_path)
    bao_cov = np.loadtxt(bao_cov_path)

    # print(bao_data)
    bao_data_df = pd.read_csv(bao_data_path, sep=' ', header=None, comment='#', usecols=([0, 1, 2]), names=(['z_red', 'dist', 'disttype']))

    idx = (bao_data_df.disttype.values == 'DM_over_rs') & (bao_data_df.z_red.values < 1.299)
    bao_data_df = bao_data_df[idx].reset_index(drop=True)
    print(bao_data_df)

    bao_cov = bao_cov[idx][:, idx]
    bao_err = np.sqrt(np.diag(bao_cov))
    z, dA_ratios, dA_ratios_err, dA_ratios_model = compute_ratio_pairs(bao_data_df, bao_cov, fix_idx=1)
    print(z)
    print(dA_ratios)
    print(dA_ratios_err)
    print(dA_ratios_model)
