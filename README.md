# cosmic-distance-duality-tests

Scripts to test the **Cosmic Distance Duality Relation (CDDR)**, also known as the **Etherington Relation**. 

The chains are obtained from running the Cobaya code with a custom supernovae likelihood (will be documented soon). It is assumed that the chains and SN, BAO data are available to run the scripts. The following is an overview of the scripts and their usage:

* `0_plot_sn_data.py`: Plots any SN data and residuals. Also outputs redshift range.
* `jla_script.py`: Functions to compute percentiles, extracting colnames from pandas dataframes, plotting distance modulus and the residuals. This script can be run to plot residuals/distance modulus. 
* `dist_ratio_calc.py`: Functions to compute ratio of luminosity distance/angular diameter distance.
    * `calc_dA_ratio()`
    * `calc_dL_ratio()`
    * `compute_ratio_pairs()`
* `compute_ratio_jla.py`: Calculates ratio of ratios and saves data to file (in the format `{SN_DATASET}_{zmin}_{zmax}_{zref}.txt)`. Uses few functions from `jla_script`, `dist_ratio_calc.compute_ratio_pairs`, the MCMC chain data, SN and BAO data.
* `eth_rel_plot.py`: Plot ratio of ratios with redshift. Uses data generated from `compute_ratio_jla.py`.
* `draw_DA.py`: Samples Gaussian angular diameter distances from BAO data to study correlations in the ratio of ratios at different redshifts for a given chain.
* `compute_chisq_corr_mat.py`: Plots the correlation matrix, using data generated from `draw_DA.py`.

## SN and BAO Data

The SN data, if installed through Cobaya, is stored in a path like this: `cobaya_packages/data/sn_data`, which has the following SNe data:

1. JLA
1. Pantheon
1. PantheonPlus
1. Union3
1. DESY5

All the datasets come among two classes, first, where magnitude (mb) is supplied, second, where distance modulus (mu) is supplied. JLA and Pantheon belong to the first class, DESY5 to the second, while PantheonPlus to both.

**Note:** Because of two classes of datasets, there are extra files, doing same thing, but handling with mu instead of magnitude. Such files are:

* `0_plot_sn_data_des.py`
* `compute_ratio_desy.py`
* `massage.py`: Masking few rows of data with large error bars.

And, to plot the results of multiple SNe datasets, the following files are created:

* `eth_rel_plot_combined.py`
* `eth_rel_plot_combined_flat.py`: Normalizing data by the quadratic curve.

It is in the list of TODOS to handle everything in the base files listed at top, and reduce these newly made scripts.

The BAO data includes the DESI DR2 data at `/cobaya_packages/data/bao_data/desi_bao_dr2`.

## TODO

* Add the custom likelihood code to generate the chains.
* Use logging instead of printing messages.
* Refactor code to follow [PEP8](https://peps.python.org/pep-0008/) style guidelines.
* Allow user-defined paths for SN and BAO data through variables or configuration.
* Document the usage of the scripts in more detail.
* Take in `FIXED_INDX` as an (optional) argument in `compute_ratio_jla.py`.
* Make `zmin` and `zmax` as optional arguements for unbinned analysis in `compute_ratio_jla.py` and other scripts.
* ~Update to correct title of the final plot generated from `eth_rel_plot.py` script.~
* ~Modify `eth_rel_plot.py` to handle the task done by `eth_rel_plot_combined.py`.~
* ~Modify `eth_rel_plot.py` to handle the task done by `eth_rel_plot_combined_flat.py`.~
* Modify `0_plot_sn_data.py` to do the task done by `0_plot_sn_data_des.py`.
* Modify `compute_ratio_jla.py` to do the task done by `compute_ratio_desy.py`, and renaming to `compute_ratio_sn.py`.
* Incorporate the effect of `massage.py` within `compute_ratio_sn.py`.
