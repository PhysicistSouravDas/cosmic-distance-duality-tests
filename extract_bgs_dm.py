"""
Script to extract D_M/r_s from the DESI BGS D_V/r_s measurement at z=0.295
by assuming a Planck18 fiducial cosmology for D_H(z).
"""

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18, FlatLambdaCDM
from astropy.constants import c
from astropy import units as u

def get_bgs_dm_rs():
    """
    Reads the DESI DR2 BAO data, finds the z=0.295 point, and calculates
    the extracted DM/rs value and the covariance scale factor.
    """
    '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'
    bao_data_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
    bao_cov_path = "/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"

    df = pd.read_csv(bao_data_path, sep=r'\s+', header=None, comment='#', usecols=[0, 1, 2], names=['z_red', 'dist', 'disttype'])
    cov = np.loadtxt(bao_cov_path)

    z_bgs = df.iloc[0]['z_red']
    dv_rs_obs = df.iloc[0]['dist']
    dv_rs_err = np.sqrt(cov[0, 0])

    assert df.iloc[0]['disttype'] == 'DV_over_rs', "First row is not DV_over_rs!"
    assert np.isclose(z_bgs, 0.295), "Redshift is not 0.295!"

    print("DESI BGS Extractor")
    print(f"z = {z_bgs}")
    print(f"DV/rs = {dv_rs_obs:.6f} +/- {dv_rs_err:.6f}")

    # theoretical DH/rs
    dH_z = Planck18.hubble_distance * Planck18.inv_efunc(z_bgs)
    rs = 147.09  # Mpc (from Planck18 paper Table 1 https://arxiv.org/pdf/1807.06209)

    dh_rs_theory = (dH_z / rs).value

    print(f"DH(z) = {dH_z:.2f}")
    print(f"rs = {rs:.2f}")
    print(f"DH/rs = {dh_rs_theory:.6f}")

    # converting to DM/rs
    dm_rs_extracted = np.sqrt( (dv_rs_obs**3) / (z_bgs * dh_rs_theory) )

    # error
    scale_factor = (3.0/2.0) * (dm_rs_extracted / dv_rs_obs)
    dm_rs_err = scale_factor * dv_rs_err

    print(f"DM/rs = {dm_rs_extracted:.6f} +/- {dm_rs_err:.6f}")
    print(f"Covariance Scale Factor = {scale_factor:.6f}\n")

    return dm_rs_extracted, scale_factor

def main():
    get_bgs_dm_rs()

if __name__ == "__main__":
    main()

### print("Speed of light", c.to(u.km/u.s))
### # cosmo = FlatLambdaCDM(Om0=0.3, H0=70)
### z = 0.295
### dL = Planck18.luminosity_distance(z)
### # dL_cosmo = cosmo.luminosity_distance(z)
### 
### print(Planck18)
### print(dL)
### print(Planck18.hubble_distance)
### print("D_H(z):", c*Planck18.inv_efunc(z))
### 

