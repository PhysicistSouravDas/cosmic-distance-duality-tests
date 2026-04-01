"""
Script to extract D_M/r_s from the DESI BGS D_V/r_s measurement at z=0.295
by assuming a Planck18 fiducial cosmology for D_H(z).
"""

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18, FlatLambdaCDM, Flatw0waCDM
from astropy.constants import c
from astropy import units as u

def get_bgs_dm_rs(w0waCDM=False, sn=None):
    """
    Reads the DESI DR2 BAO data, finds the z=0.295 point, and calculates
    the extracted DM/rs value and the covariance scale factor.

    Parameters
    ----------
    w0waCDM : boolean, optional
        Whether to use w0waCDM or the standard, Planck18.
    sn : string, optional
        SN dataset to use from DESI DR2 cosmology, among
        Pantheon+, Union3 or DESY5.
        If None (default), and w0waCDM is False, then computes Planck18
        cosmology, independent of any SNe constraints.
        If None (default), and w0waCDM is True, then computes
        DESI+CMB only.

    Returns
    -------
    dm_rs_extracted : float
        DM/rs value at z=0.295
    scale_factor : float
        Scale factor to be multiplied to covariance matrix for z=0.295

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
    if w0waCDM and not sn:
        cosmo_desi_cmb = Flatw0waCDM(
            H0=63.6,
            Om0=0.353,
            w0=-0.42,
            wa=-1.75,
        )
        print("w0waCDM cosmology with DESI+CMB")
        dH_z = cosmo_desi_cmb.hubble_distance * cosmo_desi_cmb.inv_efunc(z_bgs)
    elif w0waCDM and sn.lower() in {'pantheon+', 'pantheonplus'}:
        cosmo_desi_pantheonplus = Flatw0waCDM(
            H0=67.51,
            Om0=0.3114,
            w0=-0.838,
            wa=-0.62,
        )
        print("w0waCDM cosmology with DESI+CMB+Pantheon+")
        dH_z = cosmo_desi_pantheonplus.hubble_distance * cosmo_desi_pantheonplus.inv_efunc(z_bgs)
    elif w0waCDM and sn.lower() == 'union3':
        cosmo_desi_union3 = Flatw0waCDM(
            H0=65.91,
            Om0=0.3275,
            w0=-0.667,
            wa=-1.09
        )
        print("w0waCDM cosmology with DESI+CMB+Union3")
        dH_z = cosmo_desi_union3.hubble_distance * cosmo_desi_union3.inv_efunc(z_bgs)
    elif w0waCDM and sn.lower() == 'desy5':
        cosmo_desi_desy5 = Flatw0waCDM(
            H0=66.74,
            Om0=0.3191,
            w0=-0.752,
            wa=-0.86,
        )
        print("w0waCDM cosmology with DESI+CMB+DESY5")
        dH_z = cosmo_desi_desy5.hubble_distance * cosmo_desi_desy5.inv_efunc(z_bgs)
    elif w0waCDM and sn.lower() not in {'pantheon+', 'pantheonplus', 'union3', 'desy5'}:
        raise ValueError("'sn' value is not acceptable")
    else:
        # w0waCDM is False
        dH_z = Planck18.hubble_distance * Planck18.inv_efunc(z_bgs)
        print("Planck18 cosmology")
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

