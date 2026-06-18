"""
Script to create a 2-panel combined plot for the Etherington Reciprocity Relation:
    - Panel 1 (top): Ratio of ratios R(z) vs z (Standard)
    - Panel 2 (bottom): Normalized Ratio R(z) / Theory(z) vs z (Flattened)

Usage::

    python3 plot_eth_combined.py --data-files DATA_FILE_1 DATA_FILE_2 ...
        [--zmin ZMIN] [--zmax ZMAX] [--offset OFFSET] [--outdir OUTDIR] [--show]

Example::

    python3 plot_eth_combined.py --data-files data2/robust_ratios_JLA_0.41_1.03.txt data2/robust_ratios_PantheonPlus_0.41_1.58.txt \
        --zmin 0.0 --zmax 1.6 --offset 0.01 --outdir production_plots

Author: Sourav Das
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Putting the bands for the zbao
# source: https://arxiv.org/abs/2404.03002 # Table 1
zbands = {
    0.510: (0.4, 0.6), # LRG1
    0.706: (0.6, 0.8), # LRG2
    0.934: (0.8, 1.1), # LRG3 + ELG1
    1.321: (1.1, 1.6), # ELG2
    1.484: (0.8, 2.1), # QSO
}

# Names for the bands
z_names = {
    0.510: "LRG1",
    0.706: "LRG2",
    0.934: "LRG3+ELG1",
    1.321: "ELG2",
    1.484: "QSO",
}
# colors for background bands (same as in plot_2panel.py)
band_colors = ['#1f78b4', '#33a02c', '#6a3d9a', '#17becf', '#357322', '#e377c2']

def compute_ratio_of_ratios(dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err):
    """
    Compute R = (DL_ratio) / (DA_ratio) and error
    """
    ratio = dL_ratio / dA_ratio
    # Quadrature error propagation
    err = ratio * np.sqrt((dL_ratio_err/dL_ratio)**2 + (dA_ratio_err/dA_ratio)**2)
    return ratio, err

def normalize_ratio(quantity, z_numerator, z_denominator):
    """
    Normalize quantity by theoretical prediction [(1+z_num)/(1+z_denom)]^2
    """
    theory = ((1 + z_numerator) / (1 + z_denominator))**2
    return quantity / theory

def parse_arguments():
    parser = argparse.ArgumentParser(description="Create combined 2-panel Etherington plot")
    parser.add_argument('--data-files', nargs='+', required=True, help='List of ratio data files (.txt)')
    parser.add_argument('--zmin', type=float, default=0.0, help='Minimum z value for plotting')
    parser.add_argument('--zmax', type=float, default=1.6, help='Maximum z value for plotting')
    parser.add_argument('--offset', type=float, default=0.01, help='Offset for staggering points')
    parser.add_argument("--outdir", default="production_plots", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")
    return parser.parse_args()

def main():
    args = parse_arguments()

    # Create output dir
    os.makedirs(args.outdir, exist_ok=True)

    # --- Plotting Setup ---
    # Figure size slightly larger to accommodate two dense panels
    fig, axes = plt.subplots(2, 1, dpi=300, sharex=True)#, figsize=(10, 8))
    fig.subplots_adjust(hspace=0.05)

    ax1 = axes[0] # Top: Standard Ratio
    ax2 = axes[1] # Bottom: Flattened Ratio

    # # Color cycler
    # prop_cycle = plt.rcParams['axes.prop_cycle']
    # colors = prop_cycle.by_key()['color']
    # background BAO bands
    def plot_bao_bands(ax, add_labels=False):
        # Filter zbands keys to only those present in the current zbao data
        # In case some are cut off by zmin/zmax
        current_zbao = sorted([z for z in zbands])

        for i, zz in enumerate(current_zbao):
            b_color = band_colors[i % len(band_colors)]

            # vertical line
            ax.axvline(zz, color=b_color, alpha=0.7, linestyle='-', linewidth=1.0, zorder=-5)

            # shaded region
            z_start, z_end = zbands[zz]
            # ax.axvspan(z_start, z_end, alpha=0.15, color=b_color, ec=None, zorder=-10)
            # Special handling for the wide QSO band (1.484) to prevent overlaps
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
                ax.axvspan(z_start, z_end, alpha=0.15, color=b_color, ec=None, zorder=-10)

            # text labels along the line
            if add_labels and zz in z_names:
                ax.text(zz, 0.03, z_names[zz], rotation=90, color=b_color,
                        fontsize=10, ha='right', va='bottom',
                        transform=ax.get_xaxis_transform(), zorder=-4)

    plot_bao_bands(ax1, add_labels=False)
    plot_bao_bands(ax2, add_labels=True)

    # coloring for data points to stand out against bands
    # Red, Blue, Black, Orange, Green
    dataset_colors = ['#d62728', '#1f77b4', 'orchid', '#ff7f0e', '#2ca02c']

    # Offset logic initialization
    offset_base = args.offset
    direction_factor = 1

    # universal denominator for all ratios in the plot
    z_bao_ref = 0.706

    # Loop over datasets
    for indx, data_file in enumerate(args.data_files):
        # Read Robust Data
        data_path = Path(data_file)

        ### # Infer BAO filename: e.g., JLA_...txt -> BAO_JLA_...txt
        ### bao_data_path = data_path.parent / ('BAO_' + data_path.name)

        ### if not data_path.exists() or not bao_data_path.exists():
        ###     print(f"Warning: Skipping {data_path.name}, file or BAO counterpart not found.")
        if not data_path.exists():
            print(f"Warning: Skipping {data_path.name}, file not found.")
            continue

        ### sn_df = pd.read_csv(data_path, sep=r'\s+', escapechar='#')
        ### bao_df = pd.read_csv(bao_data_path, sep=r'\s+', escapechar='#')
        robust_df = pd.read_csv(data_path, sep='\t')

        ### # Clean columns
        ### sn_df.columns = sn_df.columns.str.strip()
        ### bao_df.columns = bao_df.columns.str.strip()

        # Extract Dataset Name (Assumes format robust_ratios_SNeNAME_zmin_zmax.txt)
        ### dataset_name = data_path.name.split('_')[0]
        dataset_name = data_path.name.split('_')[2]

        # Prepare Arrays
        ### z_numerator = sn_df.z_numerator.to_numpy()
        ### z_denominator = sn_df.z_denominator.to_numpy() # This is z_ref
        z_test = robust_df['z_test'].to_numpy()
        Rx = robust_df['R_mean'].to_numpy()
        Rx_err = robust_df['R_err'].to_numpy()

        ### # Store z_ref for theory curve (assuming all datasets use same z_ref)
        ### if z_ref_val is None:
        ###     z_ref_val = z_denominator[0]

        ### dL_ratio = sn_df.dL_ratio.to_numpy()
        ### dL_ratio_err = sn_df.dL_ratio_err.to_numpy()
        ### dA_ratio = bao_df.dA_ratio.to_numpy()
        ### dA_ratio_err = bao_df.dA_ratio_err.to_numpy()

        ### # Compute Ratios
        ### Rx, Rx_err = compute_ratio_of_ratios(dL_ratio, dA_ratio, dL_ratio_err, dA_ratio_err)
        ###
        ### # Compute Flattened Ratios (Normalized)
        ### Rx_flat = normalize_ratio(Rx, z_numerator, z_denominator)
        ### # For error, we divide by the theory (constant at z), so just scale the error
        ### Rx_flat_err = normalize_ratio(Rx_err, z_numerator, z_denominator)
        # Compute Flattened Ratios (Normalized)
        Rx_flat = normalize_ratio(Rx, z_test, z_bao_ref)
        # For error, we divide by the theory (constant at z), so just scale the error
        Rx_flat_err = normalize_ratio(Rx_err, z_test, z_bao_ref)

        # 5. Calculate Visual Offset
        # Logic: 0, +off, -off, +2off, -2off...
        if indx == 0:
            current_offset = 0.0
        else:
            if indx % 2 == 1:
                direction_factor = 1
            else:
                direction_factor = -1
            current_offset = offset_base * direction_factor * ((indx + 1) // 2)

        # color = colors[indx % len(colors)]
        color = dataset_colors[indx % len(dataset_colors)]

        # default styles
        marker_style = 'o'
        m_size = 6
        # z_order = 1
        # ignore providing zorder for now
        # let it adjust automatically

        # VIP override for Dovekie
        if 'Dovekie' in data_file:
            marker_style = '*'
            color = 'slategrey'
            m_size = 10
            # z_order = 5

        # --- Plotting Panel 1 (Top) ---
        ax1.errorbar(
            # z_numerator + current_offset,
            z_test + current_offset,
            Rx,
            yerr=Rx_err,
            fmt=marker_style,
            color=color,
            label=f'{dataset_name}' if not 'pantheonplus' in dataset_name.lower() else 'Pantheon+',
            capsize=3,
            markersize=m_size,
            elinewidth=1.5
        )

        # --- Plotting Panel 2 (Bottom) ---
        ax2.errorbar(
            # z_numerator + current_offset,
            z_test + current_offset,
            Rx_flat,
            yerr=Rx_flat_err,
            fmt=marker_style,
            color=color,
            # label=f'{dataset_name}', # Legend only needed in top panel
            capsize=3,
            markersize=m_size,
            elinewidth=1.5
        )

    # --- Theory Curves ---
    z_arr = np.linspace(args.zmin, args.zmax, 100)

    # Top Panel Theory: (1+z)^2 / (1+zref)^2
    theory_curve = ((1 + z_arr) / (1 + z_bao_ref))**2
    ax1.plot(z_arr, theory_curve, 'k-', linewidth=1.5, label=r'$\left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$')

    # Bottom Panel Theory: y = 1
    ax2.axhline(1.0, color='k', linestyle='-', linewidth=1.5, label=r'CDDR ($\eta=1$)')

    # --- Styling ---

    # Panel 1
    ax1.set_ylabel(r'$\mathcal{R}(z, z_{\rm ref})$', fontsize=16)
    ax1.legend(fontsize=13, loc='upper left', ncol=2) # 2 columns if many datasets
    ax1.tick_params(labelsize=13)
    ax1.set_xlim(args.zmin, args.zmax)

    # Panel 2
    ax2.set_xlabel(r'$z$', fontsize=16)
    # y-axis label logic: Normalized R
    ax2.set_ylabel(r'$\mathcal{R}(z, z_{\rm ref}) \Bigg/ \left(\frac{1+z}{1+z_{\rm ref}}\right)^{2}$', fontsize=16)
    ax2.tick_params(labelsize=13)
    ax2.set_xlim(args.zmin, args.zmax)

    # Optional: Fine tune y-limits if needed
    # ax2.set_ylim(0.8, 1.2)

    # Title
    fig.suptitle(f'Combined Etherington Test ($z_{{\\rm ref}}={z_bao_ref:.3f}$)', fontsize=14, y=0.92)

    # Save
    out_name = f"{args.outdir}/eth_combined_plot.png"
    plt.savefig(out_name, bbox_inches='tight')
    print(f"Combined plot saved: {out_name}")

    if args.show:
        plt.show()
    plt.close()

if __name__ == '__main__':
    main()
