# cosmic-distance-duality-tests

Scripts to test the **Cosmic Distance Duality Relation (CDDR)**, also known as the **Etherington Relation**. 

The chains are obtained from running the Cobaya code with a custom supernovae likelihood (will be documented soon). It is assumed that the chains and SN, BAO data are available to run the scripts. The following is an overview of the scripts and their usage:

* `0_plot_sn_data.py`: Plots any SN data and residuals. Also outputs redshift range.
* `jla_script.py`: Functions to compute percentiles, extracting colnames from pandas dataframes, plotting distance modulus and the residuals. This script can be run to plot residuals/distance modulus. 
* `dist_ratio_calc.py`: Functions to compute ratio of luminosity distance/angular diameter distance.
    * `calc_dA_ratio()`
    * `calc_dL_ratio()`
    * `compute_ratio_pairs()`
* `compute_ratio_jla.py`: Calculates ratio of ratios and saves data to file (in the format `{SN_DATASET}_{zmin}_{zmax}_{zref}.txt)`. Uses few functions from `jla_script`, `dist_ratio_calc.compute_ratio_pairs` and the MCMC chain data.
* `eth_rel_plot.py`: Plot ratio of ratios with redshift. Uses data generated from `compute_ratio_jla.py`.
* `draw_DA.py`: Samples Gaussian angular diameter distances from BAO data to study correlations in the ratio of ratios at different redshifts for a given chain.
* `compute_chisq_corr_mat.py`: Plots the correlation matrix, using data generated from `draw_DA.py`.

## TODO

* Add the custom likelihood code to generate the chains.
* Use logging instead of printing messages.
* Refactor code to follow [PEP8](https://peps.python.org/pep-0008/) style guidelines.
* Allow user-defined paths for SN and BAO data through variables or configuration.
* Document the usage of the scripts in more detail.
