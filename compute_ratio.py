"""
Compute ratio of distances. Uses dist_ratio_calc.compute_ratio_pairs
Saves the ratio of ratios in --outdir

Usage::

    python3 compute_ratio.py --chain-dir CHAIN_DIR --zmin ZMIN --zmax ZMAX [--zref ZREF]
        --sn-dataset SN_DATASET [--outdir OUTDIR] [--fixed-idx FIXED_IDX] [--h0 H0]

Example::

    python3 compute_ratio.py --chain-dir config14_chain --zmin 0.41 --zmax 1.03
        --sn-dataset JLA --outdir data2 --h0 70

The legacy (old) way to run is like following::

    python3 compute_ratio.py <config_file_name> <zmin> <zmax> <zref(optional)>

e.g::

    python3 compute_ratio.py ../config14_chains/ 0.41 1.03

Author: Sourav Das

TODO: Add the common helper functions in utils.py
"""

import argparse
import yaml
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
import logging

from dist_ratio_calc import compute_ratio_pairs
from jla_script import make_percentile, quadratic, col_extract, load_sn_data
from extract_bgs_dm import get_bgs_dm_rs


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

def parse_arguments():
    """
    Parse CLI arguments
    """
    parser = argparse.ArgumentParser(description="Compute distance ratios from chains")
    parser.add_argument("--chain-dir", required=True, help="Path to chain directory, e.g, config_chain")
    parser.add_argument("--zmin", type=float, required=True, help="Min redshift")
    parser.add_argument("--zmax", type=float, required=True, help="Max redshift")
    parser.add_argument("--zref", type=float, default=None, help="Reference redshift (default: [zmin+zmax]/2)")
    parser.add_argument("--sn-dataset", required=True, help="SN dataset name (e.g, JLA)")
    parser.add_argument("--outdir", default="data2", help="Output directory for ratio files")
    parser.add_argument("--fixed-idx", type=int, default=1, help="Index for fixed redshift of ratio")
    parser.add_argument("--h0", type=float, default=100.0, help="H0 for fiducial model (default: 100)")

    return parser.parse_args()

def main():
    # Logging config
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(message)s',
    )
    logger = logging.getLogger(__name__)
    # Suppress Matplotlib INFO logs —
    logging.getLogger('matplotlib').setLevel(logging.WARNING)

    args = parse_arguments()

    # Load config
    with open('config/sn_paths.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Reading sn data
    sn_data_file = os.path.join(config['base_path'], config['datasets'][args.sn_dataset]['file'])
    z_arr, m_arr, dm_arr = load_sn_data(sn_data_file, args.sn_dataset)

    # suppressing this for now. forcing the index to be 0.706 later
    ### FIXED_INDX = args.fixed_idx  # indx wrt take ratio

    # the bao path can too be moved to config.yaml kind of file later
    # DESI BAO DR2 data path
    BAO_DATA_PATH = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
    BAO_COV_PATH = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'

    bao_cov = np.loadtxt(BAO_COV_PATH)

    bao_data_df = pd.read_csv(
        BAO_DATA_PATH, sep=' ', header=None, comment='#',
        usecols=([0, 1, 2]), names=(['z_red', 'dist', 'disttype'])
    )

    # low-z bgs intercept
    # convert DV/rs at z=0.295 to DM/rs using Planck18 DH/rs assumption
    bgs_mask = np.isclose(bao_data_df['z_red'], 0.295) & (bao_data_df['disttype'] == 'DV_over_rs')
    if bgs_mask.any():
        b_idx = np.where(bgs_mask)[0][0]
        logger.info("Intercepted z=0.295 BGS point. Dynamically extracting DM/rs...")
        if args.sn_dataset.lower() in {'pantheon+', 'pantheonplus', 'union3', 'desy5'}:
            # DESI+CMB with corresponding SN
            dm_val, scale_factor = get_bgs_dm_rs(w0waCDM=True, sn=args.sn_dataset)
        else:
            # Planck18 FlatLambdaCDM
            dm_val, scale_factor = get_bgs_dm_rs()
        bao_data_df.at[b_idx, 'dist'] = dm_val
        bao_data_df.at[b_idx, 'disttype'] = 'DM_over_rs'
        bao_cov[b_idx, :] *= scale_factor
        bao_cov[:, b_idx] *= scale_factor
    # end low-z bgs intercept

    idx = (bao_data_df.disttype.values == 'DM_over_rs') & (bao_data_df.z_red.values < np.max(z_arr))
    print(np.max(z_arr))
    bao_data_df = bao_data_df[idx].reset_index(drop=True)
    print(bao_data_df)

    bao_cov = bao_cov[idx][:, idx]
    bao_err = np.sqrt(np.diag(bao_cov))

    # Take the z_red values from bao dataframe
    zbao = bao_data_df.z_red.to_numpy()

    # Forced reference index to the BAO point at z=0.706 to prevent any array shift bugs
    FIXED_INDX = np.argmin(np.abs(zbao - 0.706))

    # config11: z=0.41 to 0.80 (zref=0.605)
    # config13: z=0.60 to 1.03 (zref=0.815)
    # zmin and zmax here corresponds to the zbin where we want to do the fit
    config_file = args.chain_dir
    zmin = args.zmin
    zmax = args.zmax
    if args.zref is None:
        zref = (zmin + zmax)/2.
    else:
        zref = args.zref

    logger.info(f"Chain read at: {config_file}/1.txt")
    logger.info(f"zmin, zmax, zref(passed/derived): {zmin}, {zmax}, {zref}")
    logger.info(f"Taking ratio w.r.t z_{FIXED_INDX}={zbao[FIXED_INDX]}")
    logger.info(f"Using H0 = {args.h0} km/s/Mpc")

    chain_path = f'{config_file}/1.txt'
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    a_sn = chain_data['a_sn'].to_numpy()
    b_sn = chain_data['b_sn'].to_numpy()
    wts = chain_data['weight'].to_numpy()

    # z_arr = np.linspace(zmin, zmax) # won't use this, only calculate at zbao

    curves = np.zeros((a_sn.size, zbao.size))

    for ii in range(a_sn.size):
        curves[ii] = quadratic(zbao, a_sn[ii], b_sn[ii], zref)

    percentile_arr = make_percentile(curves, weights=wts)

    mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(args.h0, 0.3).luminosity_distance(zbao).value)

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

    # some logging
    logger.info(f"{z} # z")
    logger.info(f"{dL_ratios} # dL_ratios")
    logger.info(f"{dL_ratios_err} # dL_ratios_err")
    logger.info(f"{dL_ratios_model} # dL_ratios_model")
    logger.info(f"{dA_ratios} # dA_ratios")
    logger.info(f"{dA_ratios_err} # dA_ratios_err")
    logger.info(f"{dA_ratios_model} # dA_ratios_model")

    # Writing data to a file
    # Create code to save the file in a directory, e.g: ./data/
    DATA_SAVE_PATH = args.outdir
    SN_DATASET = extract_dataset_name(sn_data_file)
    DATA_SAVE_FILE = f'{SN_DATASET}_{zmin}_{zmax}_{zref}.txt'
    data_header = 'z_numerator z_denominator dL_ratio dL_ratio_err dL_ratio_model'
    # For corresponding BAO ratios
    data_header_bao = 'z_numerator z_denominator dA_ratio dA_ratio_err dA_ratio_model'

    z_numerator = zbao[zbao != zbao[FIXED_INDX]]
    z_denom = 0.0*z_numerator
    z_denom[:] = zbao[FIXED_INDX]

    os.makedirs(DATA_SAVE_PATH, exist_ok=True)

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
    logger.info(f'Data saved to {DATA_SAVE_PATH}/{DATA_SAVE_FILE}')
    logger.info(f'Corresponding BAO data saved to {DATA_SAVE_PATH}/BAO_{DATA_SAVE_FILE}')

if __name__ == "__main__":
    main()

