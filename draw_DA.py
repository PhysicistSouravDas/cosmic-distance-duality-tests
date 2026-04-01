"""
Samples Gaussian angular diameter distances from BAO data to find the
correlation in the ratio of ratios at different redshifts for a given chain.
Also finds the p-value.

Run the script as in following::

    python3 draw_DA.py --chain config11_chains --zmin 0.41 --zmax 0.80 \
            [--zref zref_value (optional)] [--bao-data bao/data/path]

The default path is set to DESI DR2 data, and omitting `--bao-data` flag will
result in either using the default data or `FileNotFoundError`.

Or, pass every setting in a yaml file and provide the path to the yaml file::

    python3 draw_DA.py --yaml config.yaml

(Depracated) Old way::

    python3 draw_DA.py config11_chains 0.41 0.80

Author: Sourav Das
"""
# TODO: The object returned from argparse is not same as returned from
# the read YAML file, so we cannot access argparse_args and yaml_args
# using the same dot notation. The next thing is to implement that so
# that we can access the args/params using the dot notation from the
# YAML file too.

import os
import argparse
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
import sys
import yaml
from extract_bgs_dm import get_bgs_dm_rs

WRITE_FILES = False  # save matrices and all other files to text files

def col_extract(fname):
    """
    Extracts column names from a file's comment header, and return as list
    """
    f = open(fname)
    line = f.readline()
    f.close()
    line = line.split()[1:]
    return line

def mu2DL(mu, in_Mpc=True):
    if in_Mpc: return 10**((mu - 25.)/5.)
    return 10**((mu + 5.)/5.)

def dM2dA(dM, z): return dM/(1+z)

def quadratic(z, a, b, zref):
    return a*(z-zref)**2 + b*(z-zref)

def args_parse():
    """
    Parse the arguments using argparse.ArgumentParser()
    Enforces that either `--yaml` is passed or other args, not both of the
    classes of args together.

    Returns args object containing all argument values.
    The returned args with YAML mode and CLI mode is consistent, so that it
    can be easily treated elsewhere in the code.
    """
    parser = argparse.ArgumentParser(
                description='Find covariance and p-value from chains'
            )
    yaml_group = parser.add_argument_group(
                "YAML mode (mutually exclusive with the CLI mode)"
            )
    yaml_group.add_argument("--yaml", help="Path to yaml config file")

    cli_group = parser.add_argument_group(
                "CLI mode (mutually exclusive with the YAML mode)"
            )
    cli_group.add_argument("--chain", help="Path to Cobaya chain folder")
    cli_group.add_argument("--zmin", type=float, help="Min z value")
    cli_group.add_argument("--zmax", type=float, help="Max z value")
    cli_group.add_argument("--zref", type=float, help="zref value")
    cli_group.add_argument("--bao-data", help="Full path to BAO data")
    cli_group.add_argument("--outdir", default="data2", help="Output directory for matrices")
    cli_group.add_argument("--sn-dataset", default="SN", help="Name of the SN dataset")

    args = parser.parse_args()

    # enforcing only one mode is active
    using_yaml = args.yaml is not None
    using_manual = (args.chain is not None or args.zmin is not None
                    or args.zmax is not None)

    if using_yaml and using_manual:
        parser.error("--yaml cannot be used with --chain, --zmin, --zmax")
    if not using_yaml and not using_manual:
        parser.error("Specify either --yaml or --chain, --zmin, --zmax")

    # required args
    required = ['chain', 'zmin', 'zmax',]# 'bao_data']

    # Read the yaml file if provided, and add in args
    if using_yaml:
        with open(args.yaml) as f:
            config = yaml.safe_load(f)
        # validate that the required args are as keywords
        for r in required:
            if config.get(r) is None:
                parser.error(f"Please provide {r} in YAML config file.")
        return config

    # validate the required args
    for r in required:
        if getattr(args, r) is None:
            parser.error(f"--{r.replace('_', '-')} is required in CLI mode.")

    if args.zref is None:
        args.zref = (args.zmin + args.zmax) / 2.0

    return args

if __name__ == '__main__':

    np.random.seed(42)  # for reproducibility
    args = args_parse()
    print("Passed args:")
    print(f"config_file: {args.chain}")
    print(f"zmin, zmax, zref(passed/derived): {args.zmin}, {args.zmax}, {args.zref}")
    # bao_data_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_2024_gaussian_bao_ALL_GCcomb_mean.txt'
    # bao_cov_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_2024_gaussian_bao_ALL_GCcomb_cov.txt'
    # desi dr2
    bao_data_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
    bao_cov_path = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'

    dM_cov = np.loadtxt(bao_cov_path)

    dM_data_df = pd.read_csv(bao_data_path, sep=' ', header=None, comment='#', usecols=([0, 1, 2]), names=(['z_red', 'dist', 'disttype']))

    # low-z bgs intercept
    # dynamically conver DV/rs at z=0.295 to DM/rs
    bgs_mask = np.isclose(dM_data_df['z_red'], 0.295) & (dM_data_df['disttype'] == 'DV_over_rs')
    if bgs_mask.any():
        b_idx = np.where(bgs_mask)[0][0]
        print("Intercepted z=0.295 BGS point. Dynamically extracting DM/rs...")
        if args.sn_dataset.lower() in {'pantheon+', 'pantheonplus', 'union3', 'desy5'}:
            # DESI+CMB with corresponding SN
            dm_val, scale_factor = get_bgs_dm_rs(w0waCDM=True, sn=args.sn_dataset)
        else:
            # Planck18 FlatLambdaCDM
            dm_val, scale_factor = get_bgs_dm_rs()
        dM_data_df.at[b_idx, 'dist'] = dm_val
        dM_data_df.at[b_idx, 'disttype'] = 'DM_over_rs'
        dM_cov[b_idx, :] *= scale_factor
        dM_cov[:, b_idx] *= scale_factor
    # end low-z bgs interception

    # dynamically filter BAO points within [zmin, zmax]
    idx = (dM_data_df.disttype.values == 'DM_over_rs') & (dM_data_df.z_red.values >= args.zmin) & (dM_data_df.z_red.values <= args.zmax)
    dM_data_df = dM_data_df[idx].reset_index(drop=True)
    print(dM_data_df)

    dM_cov = dM_cov[idx][:, idx]
    dM_err = np.sqrt(np.diag(dM_cov))
    dM_mean = dM_data_df['dist'].to_numpy()
    zbao = dM_data_df['z_red'].to_numpy()

    # change dM to dA: dM = (1+z)*dA
    # dA_ratio = dA_ratio * (1+z1)/(1+z2)
    # dA_ratio_err = np.sqrt((DM2_err/DM2)**2 + (DM1_err/DM1)**2)
    dA_mean = dM2dA(dM_mean, zbao)
    dA_err = dM2dA(dM_err, zbao)  # needs to be checked

    # compute full covariance matrix for dA to preserve physical correlations
    dA_cov = dM_cov / np.outer(1+zbao, 1+zbao)

    print("bao_err^2:", dA_err**2)
    print("zbao: ", zbao)
    # print(bao_err**2)
    # print(bao_cov)

    # config11: z=0.41 to 0.80 (zref=0.605)
    # config13: z=0.60 to 1.03 (zref=0.815)
    # command line args
    # config_file = sys.argv[1]
    # zmin = float(sys.argv[2])
    # zmax = float(sys.argv[3])
    # zref = float(sys.argv[4]) if len(sys.argv) > 4 else (zmin + zmax)/2.
    ### args = args_parse()
    ### print("Passed args:")
    ### print(f"config_file: {args.chain}")
    ### print(f"zmin, zmax, zref(passed/derived): {args.zmin}, {args.zmax}, {args.zref}")

    chain_path = f'{args.chain}/1.txt'
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    # print(chain_data)
    # print(len(chain_data.index))
    chain_len = len(chain_data.index)

    ### # generating n random numbers from a Gaussian distribution
    ### da1_arr_gauss = np.random.normal(dA_mean[0], dA_err[0], chain_len)
    ### da2_arr_gauss = np.random.normal(dA_mean[1], dA_err[1], chain_len)
    ### da3_arr_gauss = np.random.normal(dA_mean[2], dA_err[2], chain_len)
    ###
    ### # compute ratio for each chain line
    ### mu1_arr = np.zeros(chain_len)
    ### mu2_arr = np.zeros(chain_len)
    ### mu3_arr = np.zeros(chain_len)

    # find the BAO point closest to 0.706 to act as denominator for the ratios
    ref_idx = np.argmin(np.abs(zbao - 0.706))
    zbao_ref = zbao[ref_idx]
    print(f"Using BAO point at z={zbao_ref} as the ratio denominator")

    # generate N multivariate random samples from BAO data
    da_arr_gauss = np.random.multivariate_normal(dA_mean, dA_cov, size=chain_len).T

    # compute DL for each BAO redshift across all chain steps
    mu_arr = np.zeros((len(zbao), chain_len))
    mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(zbao).value)

    for ii, each_chain in enumerate(chain_data.iterrows()):
        ### mu_fid1 = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(zbao[0]).value)
        ### mu_fid2 = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(zbao[1]).value)
        ### mu_fid3 = 25. + 5.*np.log10(FlatLambdaCDM(100, 0.3).luminosity_distance(zbao[2]).value)
        ### mu1_arr[ii] = mu_fid1 + quadratic(zbao[0], each_chain[1]['a_sn'], each_chain[1]['b_sn'], zref=zref)
        ### mu2_arr[ii] = mu_fid2 + quadratic(zbao[1], each_chain[1]['a_sn'], each_chain[1]['b_sn'], zref=zref)
        ### mu3_arr[ii] = mu_fid3 + quadratic(zbao[2], each_chain[1]['a_sn'], each_chain[1]['b_sn'], zref=zref)
        a_sn = each_chain[1]['a_sn']
        b_sn = each_chain[1]['b_sn']
        mu_arr[:, ii] = mu_fid + quadratic(zbao, a_sn, b_sn, zref=args.zref)

    ### dl1_arr = mu2DL(mu1_arr)
    ### dl2_arr = mu2DL(mu2_arr)
    ### dl3_arr = mu2DL(mu3_arr)
    dl_arr = mu2DL(mu_arr)

    ### R1_arr = (dl1_arr/dl2_arr) / (da1_arr_gauss/da2_arr_gauss)
    ### R2_arr = (dl3_arr/dl2_arr) / (da3_arr_gauss/da2_arr_gauss)
    # compute the full N x chain_len ratio array relative to the ref_idx
    R_full = (dl_arr / dl_arr[ref_idx]) / (da_arr_gauss / da_arr_gauss[ref_idx])

    ### R1_arr_mean = np.average(R1_arr, weights=chain_data['weight'].to_numpy())
    ### R2_arr_mean = np.average(R2_arr, weights=chain_data['weight'].to_numpy())
    # mask out the reference point itself
    mask = np.arange(len(zbao)) != ref_idx
    R_arr = R_full[mask]
    z_test = zbao[mask]
    wts = chain_data['weight'].to_numpy()

    # construction of covariance matrix to see correlation between data at diff z
    # despite the name corr_mat, it is not a correlation matrix, but a cov_mat
    ### corr_mat = np.zeros((2, 2))
    ###
    ### corr_mat[0, 0] = np.sum((R1_arr - R1_arr_mean)**2) / (chain_len - 1)
    ### corr_mat[1, 1] = np.sum((R2_arr - R2_arr_mean)**2) / (chain_len - 1)
    ### corr_mat[0, 1] = np.sum((R1_arr - R1_arr_mean)*(R2_arr - R2_arr_mean)) / (chain_len - 1)
    ### corr_mat[1, 0] = corr_mat[0, 1]
    # weighted mean and covariance matrix
    R_arr_mean = np.average(R_arr, axis=1, weights=wts)
    corr_mat = np.cov(R_arr, aweights=wts)
    print("Correlation Matrix:")
    print(corr_mat)
    ### if WRITE_FILES: np.savetxt('corr_mat_draw_DA.txt', corr_mat)
    ### print(R1_arr_mean)
    ### print(R2_arr_mean)
    # always save to outdir
    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, f"cov_mat_{args.sn_dataset}_{args.zmin}_{args.zmax}.txt")
    np.savetxt(out_path, corr_mat)
    print(f"Saved covariance matrix to {out_path}")

    # save the robust mean ratios and z_test for downstream fitting/plotting
    data_out_path = os.path.join(args.outdir, f"robust_ratios_{args.sn_dataset}_{args.zmin}_{args.zmax}.txt")
    robust_df = pd.DataFrame({
        'z_test': z_test,
        'R_mean': R_arr_mean,
        'R_err': np.sqrt(np.diag(corr_mat))  # diagonal errors for plotting
    })
    robust_df.to_csv(data_out_path, sep='\t', index=False)
    print(f"Saved robust ratios to {data_out_path}")

    print("Mean Ratios:", R_arr_mean)
    print("Test Redshifts:", z_test)

    # plt.subplot(1, 2, 1)
    # plt.hist(R1_arr, bins=50)
    # plt.subplot(1, 2, 2)
    # plt.hist(R2_arr, bins=50)
    # plt.show()


    # corr_mat[0, 0]
    ### z_arr = np.linspace(0, 1.3)
    ###
    ### z_bao = np.array([zbao[0], zbao[2]])
    ### R_arr_mean = np.array([R1_arr_mean, R2_arr_mean])

    print("matrices")
    ### chisq = (((1+z_bao)/(1+zbao[1]))**2 - R_arr_mean).T @ np.linalg.inv(corr_mat) @ (((1+z_bao)/(1+zbao[1]))**2 - R_arr_mean)
    theory = ((1 + z_test) / (1 + zbao_ref))**2
    delta = theory - R_arr_mean
    print("DATA", R_arr_mean)
    print("MODEL", theory)

    chisq = delta.T @ np.linalg.inv(corr_mat) @ delta
    print("DATA-MODEL:", delta)
    print("INV:", np.linalg.inv(corr_mat))
    dof = len(z_test)
    print("chisq:", chisq)
    print("p val:", 1 - stats.chi2.cdf(chisq, dof))

    print("diagonalized cov mat")
    ### chisq = (((1+z_bao)/(1+zbao[1]))**2 - R_arr_mean).T @ np.linalg.inv(np.diag(np.diag(corr_mat))) @ (((1+z_bao)/(1+zbao[1]))**2 - R_arr_mean)
    chisq_diag = delta.T @ np.linalg.inv(np.diag(np.diag(corr_mat))) @ delta
    print("chisq_diag:", chisq_diag)
    print("p val:", 1 - stats.chi2.cdf(chisq_diag, dof))
    # print(z_bao)
    # print(R_arr_mean)
    # print(((1+z_bao)/(1+zbao[1]))**2)

    # plt.plot(z_arr, ((1+z_arr)/(1+zbao[1]))**2, label=r'$\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$')
    # plt.errorbar(
    #     zbao[0], R1_arr_mean,
    #     np.sqrt(corr_mat[0, 0]),
    #     fmt='.',
    #     label=r'$\frac{D_{L}(z_1)/D_{L}(z_{\rm ref})}{D_{A}(z_1)/D_{A}(z_{\rm ref})}$',
    #     capsize=3
    #     )
    # plt.errorbar(
    #     zbao[2],
    #     R2_arr_mean,
    #     np.sqrt(corr_mat[1, 1]),
    #     fmt='.',
    #     label=r'$\frac{D_{L}(z_3)/D_{L}(z_{\rm ref})}{D_{A}(z_3)/D_{A}(z_{\rm ref})}$',
    #     capsize=3
    #     )
    # plt.show()
