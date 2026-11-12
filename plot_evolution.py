"""
Script to fit alpha and dM/dz using emcee and plot normalized 2-panel results
for Pantheon+ and Union3.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import emcee

# bao bands from DESI DR2
zbands = {
    0.510: (0.4, 0.6), # LRG1
    0.706: (0.6, 0.8), # LRG2
    0.934: (0.8, 1.1), # LRG3 + ELG1
    1.321: (1.1, 1.6), # ELG2
    1.484: (0.8, 2.1), # QSO
}

z_names = {
    0.510: "LRG1",
    0.706: "LRG2",
    0.934: "LRG3+ELG1",
    1.321: "ELG2",
    1.484: "QSO",
}

band_colors = ['teal', 'steelblue', 'mediumpurple', 'seagreen', 'slategrey']
band_colors = ['#1f78b4', '#33a02c', '#6a3d9a', '#17becf', '#357322', '#e377c2']

# models
def model_alpha(z, alpha, zref=0.706):
    return ((1 + z) / (1 + zref))**alpha

def model_dmdz(z, dmdz, zref=0.706):
    return ((1 + z) / (1 + zref))**2 * 10**(0.2 * dmdz * (z - zref))

# mcmc
def log_prior(theta, param_type):
    param = theta[0]
    if param_type == 'alpha' and -5.0 < param < 5.0:
        return 0.0
    if param_type == 'dmdz' and -2.0 < param < 2.0:
        return 0.0
    return -np.inf

def log_likelihood(theta, z, R_data, inv_cov, param_type):
    if param_type == 'alpha':
        model_R = model_alpha(z, theta[0])
    elif param_type == 'dmdz':
        model_R = model_dmdz(z, theta[0])
    else:
        raise ValueError("'param_type' can only be 'alpha' or 'dmdz'")

    diff = R_data - model_R
    return -0.5 * (diff.T @ inv_cov @ diff)

def log_probability(theta, z, R_data, inv_cov, param_type):
    lp = log_prior(theta, param_type)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, z, R_data, inv_cov, param_type)

def run_mcmc(z, R_data, cov_mat, param_type, p0_guess):
    inv_cov = np.linalg.inv(cov_mat)
    nwalkers = 32
    ndim = 1

    # initialize walkers around guess value
    pos = p0_guess + 1e-4 * np.random.randn(nwalkers, ndim)

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(z, R_data, inv_cov, param_type))
    sampler.run_mcmc(pos, 2000, progress=True)

    # burn-in discard + flatten
    flat_samples = sampler.get_chain(discard=500, thin=15, flat=True)
    full_flat_samples = sampler.get_chain(flat=True)
    return flat_samples, full_flat_samples

# plotting
def plot_bao_bands(ax, add_labels=False):
    current_zbao = sorted(list(zbands.keys()))
    for i, zz in enumerate(current_zbao):
        b_color = band_colors[i % len(band_colors)]
        ax.axvline(zz, color=b_color, alpha=0.7, linestyle='-', linewidth=1.0, zorder=-5)
        z_start, z_end = zbands[zz]

        if abs(zz - 1.484) <= 0.01:
            # use hatching instead of solid fill
            # facecolor none ensures underlying bands show through
            ax.axvspan(
                z_start,
                z_end,
                facecolor='none',
                edgecolor=b_color,
                hatch='///',
                alpha=0.3,
                zorder=-4
            )
        else:
            # standard solid fill for distinct bands
            ax.axvspan(z_start, z_end, alpha=0.15, color=b_color, zorder=-10)
        if add_labels and zz in z_names:
            ax.text(zz, 0.03, z_names[zz], rotation=90, color=b_color,
                    fontsize=10, ha='right', va='bottom', transform=ax.get_xaxis_transform(), zorder=-4)

def main():

    # for reproducibility
    np.random.seed(42)
    datasets = [
		("PantheonPlus", "data2/robust_ratios_PantheonPlus_0.41_1.58.txt", "data2/cov_mat_PantheonPlus_0.41_1.58.txt"),
        ("Union3", "data2/robust_ratios_Union3_0.41_1.58.txt", "data2/cov_mat_Union3_0.41_1.58.txt")
    ]
    dataset_colors = ['#1f77b4', 'orchid'] # match with plot_eth_combined.py

    z_bao_ref = 0.706
    z_plot = np.linspace(0.4, 1.6, 200)

    fig, axes = plt.subplots(2, 1, dpi=300, sharex=True)
    fig2, axes2 = plt.subplots(2, 1, figsize=(12, 4), dpi=300, sharex=True)
    fig.subplots_adjust(hspace=0.05)

    for idx, (name, robust_file, cov_file) in enumerate(datasets):
        ax = axes[idx]
        ax2 = axes2[idx]
        plot_bao_bands(ax, add_labels=(idx == 1))

        # load data
        df = pd.read_csv(robust_file, sep='\t')
        cov = np.loadtxt(cov_file)
        z_test = df['z_test'].to_numpy()
        R_mean = df['R_mean'].to_numpy()
        R_err = df['R_err'].to_numpy()

        # run mcmc
        samples_alpha, full_samples_alpha = run_mcmc(z_test, R_mean, cov, 'alpha', [2.0])
        samples_dmdz, full_samples_dmdz = run_mcmc(z_test, R_mean, cov, 'dmdz', [0.0])

        ax2.plot(full_samples_alpha, lw=0.5, c='green', label=rf'$\alpha$ {name}')
        ax2.plot(samples_alpha, lw=0.5, c='cyan', alpha=0.4, label=rf'$\alpha$ (with burn-in) {name}')
        # ax2.plot(full_samples_dmdz, lw=0.5, c='red', label=r'$dM/dz$')
        ax2.legend()

        # calculate model percentiles (normalized by CDDR)
        cddr_norm_plot = ((1 + z_plot) / (1 + z_bao_ref))**2
        cddr_norm_data = ((1 + z_test) / (1 + z_bao_ref))**2

        # alpha model arrays
        model_alpha_evals = np.array([model_alpha(z_plot, a) / cddr_norm_plot for a in samples_alpha[:, 0]])
        alpha_med = np.percentile(model_alpha_evals, 50, axis=0)
        alpha_low = np.percentile(model_alpha_evals, 16, axis=0)
        alpha_high = np.percentile(model_alpha_evals, 84, axis=0)
        alpha_val, alpha_err = np.median(samples_alpha), np.std(samples_alpha)

        # dMdz model arrays
        model_dmdz_evals = np.array([model_dmdz(z_plot, d) / cddr_norm_plot for d in samples_dmdz[:, 0]])
        dmdz_med = np.percentile(model_dmdz_evals, 50, axis=0)
        dmdz_low = np.percentile(model_dmdz_evals, 16, axis=0)
        dmdz_high = np.percentile(model_dmdz_evals, 84, axis=0)
        dmdz_val, dmdz_err = np.median(samples_dmdz), np.std(samples_dmdz)

        print(f"--- {name} Results ---")
        print(f"alpha: {alpha_val:.3f} +/- {alpha_err:.3f}")
        print(f"dM/dz: {dmdz_val:.3f} +/- {dmdz_err:.3f}")

        color = dataset_colors[idx % len(dataset_colors)]
        label = "Pantheon+" if "plus" in name.lower() else name
        # plot data (normalized)
        ax.errorbar(z_test, R_mean / cddr_norm_data, yerr=R_err / cddr_norm_data,
                    fmt='o', color=color, capsize=3, label=f'{label}', markersize=6, elinewidth=1.5)

        # plot theory (y=1)
        ax.axhline(1.0, color='k', linestyle='-', linewidth=1.5,)# label=r"$\left(\frac{1+z}{1+z_{\rm ref}}\right)^2$")

        # plot alpha model
        ax.plot(z_plot, alpha_med, color='blue', lw=2, label=rf'$\alpha = {alpha_val - 2.0:.2f} \pm {alpha_err:.2f}$')
        ax.fill_between(z_plot, alpha_low, alpha_high, color='blue', alpha=0.2)

        # plot dMdz model
        ax.plot(z_plot, dmdz_med, color='red', lw=2, label=rf'$dM/dz = {dmdz_val:.2f} \pm {dmdz_err:.2f}$')
        ax.fill_between(z_plot, dmdz_low, dmdz_high, color='red', alpha=0.2)

        ax.set_ylabel(r'$\mathcal{R}(z, z_{\rm ref}) \Bigg/ \left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$', fontsize=16)
        ax.tick_params(labelsize=13)
        ax.legend(fontsize=13, loc='upper left',)# ncol=2)
        ax.set_xlim(0.4, 1.6)
        ax.set_ylim(0.937389, 1.092699) # keeping the ylims same to eth_rel_plot

    axes[1].set_xlabel(r'$z$', fontsize=16)
    axes2[1].set_xlabel("MCMC Step")

    # plt.tight_layout()
    fig.savefig('production_plots/eth_evolution_panels.pdf', bbox_inches='tight')
    print("Saved plot to production_plots/eth_evolution_panels.pdf")
    fig2.tight_layout()
    fig2.savefig('diagnostic_plots/mcmc_trace.png')

if __name__ == "__main__":
    main()

