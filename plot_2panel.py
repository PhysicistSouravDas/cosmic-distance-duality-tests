"""
Script to create a 2-panel stacked plot for the paper:
    - Panel 1 (top): Distance modulus (mu - 5logh) with SN data points
    - Panel 2 (bottom): Residual (mu - mu_fid)

The plot is standardized to H0=100 (h=1), which renders the quantity mu - 5log(h).

Usage::

    python3 plot_2panel.py --chain-dir CHAIN_DIR --zmin ZMIN --zmax ZMAX
        --sn-dataset SN_DATASET [--outdir OUTDIR] [--h0 H0] [--show]

Example::

    python3 plot_2panel.py --chain-dir pantheonplus_041_158_0995 --zmin 0.41 --zmax 1.58
        --sn-dataset PantheonPlus --outdir production_plots --show

Author: Sourav Das
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
import yaml

# local imports
from jla_script import col_extract, quadratic, make_percentile, load_sn_data

def cubic(z, a, b, c, zref):
    return a*(z-zref)**3 + b*(z-zref)**2 + c*(z-zref)

# Cosmo params
_Om0 = 0.3  # matter density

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

def parse_arguments():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description="Create 2-panel paper plot: mu and residual")
    parser.add_argument("--chain-dir", required=True, help="Path to chain directory")
    parser.add_argument("--zmin", type=float, required=True, help="Min redshift")
    parser.add_argument("--zmax", type=float, required=True, help="Max redshift")
    parser.add_argument("--sn-dataset", required=True, help="SN dataset name (e.g, PantheonPlus)")
    parser.add_argument("--h0", type=float, default=100.0, help="H0 for fiducial model (default: 100)")
    parser.add_argument("--outdir", default="production_plots", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")

    return parser.parse_args()

def main():
    args = parse_arguments()

    # Set H0 and calculate the shift 5log(h)
    _H0 = args.h0
    h = _H0 / 100.0
    mu_shift = 5.0 * np.log10(h)

    # Load Config to get data paths
    with open('config/sn_paths.yaml', 'r') as f:
        config = yaml.safe_load(f)

    sn_path = os.path.join(config['base_path'], config['datasets'][args.sn_dataset]['file'])

    # Create output dir
    os.makedirs(args.outdir, exist_ok=True)

    # Load Chain
    chain_path = os.path.join(args.chain_dir, '1.txt')
    colnames = col_extract(chain_path)
    chain_data = pd.read_csv(chain_path, sep=r'\s+', comment='#', names=colnames)
    a_sn = chain_data['a_sn'].to_numpy()
    b_sn = chain_data['b_sn'].to_numpy()
    wts = chain_data['weight'].to_numpy()

    # Compute zref (midpoint) and create z array for plotting model
    zref = (args.zmin + args.zmax) / 2.0
    z_arr = np.linspace(args.zmin, args.zmax, 100)

    # Compute residual curves from chain
    curves = np.zeros((a_sn.size, z_arr.size))
    if 'c_sn' in chain_data.columns:
        c_sn = chain_data['c_sn'].to_numpy()
        for ii in range(a_sn.size):
            curves[ii] = cubic(z_arr, a_sn[ii], b_sn[ii], c_sn[ii], zref)
    else:
        for ii in range(a_sn.size):
            curves[ii] = quadratic(z_arr, a_sn[ii], b_sn[ii], zref)

    percentile_arr = make_percentile(curves, weights=wts)

    # Fiducial Model Universe mu --> mu + 5log(h)
    mu_fid = 25. + 5.*np.log10(FlatLambdaCDM(_H0, _Om0).luminosity_distance(z_arr).value)
    mu_fid += mu_shift

    # Load SN observational data using Unified Loader
    z_obs, m_obs, dm_obs = load_sn_data(sn_path, args.sn_dataset)

    # Filter SN data to z-range
    mask = (z_obs >= args.zmin) & (z_obs <= args.zmax)
    z_obs_filtered = z_obs[mask]
    m_obs_filtered = m_obs[mask]
    dm_obs_filtered = dm_obs[mask]

    # zbao bands
    BAO_DATA_PATH = '/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/cobaya_packages/data/bao_data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt'
    bao_data_df = pd.read_csv(
        BAO_DATA_PATH,
        sep=' ',
        header=None,
        comment='#',
        usecols=([0, 1, 2]),
        names=(['z_red', 'dist', 'disttype'])
    )
    bao_data_df = bao_data_df[
        (bao_data_df.disttype.values == 'DM_over_rs') &
        (bao_data_df.z_red >= args.zmin) &
        (bao_data_df.z_red <= args.zmax)
    ]
    zbao = bao_data_df.z_red
    # end zbao

    # Calculate M (Offset) to align data with H0=100 Fiducial Model
    # This effectively converts m_obs to mu - 5log(h)
    idx = np.argsort(z_obs_filtered)
    mu_theory_at_obs = 25. + 5.*np.log10(FlatLambdaCDM(_H0, _Om0).luminosity_distance(z_obs_filtered[idx]).value)
    mu_theory_at_obs += mu_shift
    M = np.mean(m_obs_filtered[idx] - mu_theory_at_obs)

    print(f"Calculated offset M (approx {args.sn_dataset} calibration): {M:.4f}")

    # Plotting

    # Create figure with 2 panels, sharing x axis
    # fig, axes = plt.subplots(2, 1, dpi=300, sharex=True,)# figsize=(8, 8))
    # fig.subplots_adjust(hspace=0.05)
    # Detect whether QSO band overflows beyond zmax -> broken axis needed
    qso_zend = zbands.get(1.484, (None, None))[1]  # 2.1
    has_qso_overflow = (
        qso_zend is not None
        and qso_zend > args.zmax
        and any(abs(z - 1.484) < 0.01 for z in zbao)
    )

    if has_qso_overflow:
        fig = plt.figure(dpi=300)
        # Width ratios proportional to z-range so the scale stays honest
        # width_ratios = [args.zmax - args.zmin, qso_zend - args.zmax]
        right_panel_frac = 0.06  # takes 6 % of the size
        width_ratios = [1.0 - right_panel_frac, right_panel_frac]
        gs = GridSpec(2, 2, figure=fig,
                      width_ratios=width_ratios, hspace=0.05, wspace=0.04)
        ax1  = fig.add_subplot(gs[0, 0])
        ax1r = fig.add_subplot(gs[0, 1], sharey=ax1)
        ax2  = fig.add_subplot(gs[1, 0], sharex=ax1)
        ax2r = fig.add_subplot(gs[1, 1], sharey=ax2, sharex=ax1r)
        ax1.set_xlim(args.zmin, args.zmax)
        ax1r.set_xlim(args.zmax, qso_zend)
        ax2.set_xlim(args.zmin, args.zmax)
        ax2r.set_xlim(args.zmax, qso_zend)
    else:
        fig, _axes = plt.subplots(2, 1, dpi=300, sharex=True)
        ax1, ax2 = _axes
        ax1r = ax2r = None

    fig.subplots_adjust(hspace=0.05)

    def add_break_marks(ax_l, ax_r):
        """
        Draws consistent, parallel diagonal slashes.
        Uses figure coordinates to ensure slopes match exactly across panels.
        """
        fig = ax_l.get_figure()

        # Standardize the slash appearance
        dx = 0.006   # Horizontal length in figure fraction
        dy = 0.005   # Vertical length in figure fraction
        gap = 0.011  # Distance between the parallel // slashes

        # 1. Hide the "inner" spines to create the gap
        ax_l.spines['right'].set_visible(False)
        ax_r.spines['left'].set_visible(False)

        # 2. Kill the ticks on the left side of the right panel
        ax_r.tick_params(left=False, which='both', labelleft=False)

        # Function to draw the marks after the layout is finalized
        def _draw_marks(renderer):
            # Get actual pixel-to-figure positions of the panels
            pos_l = ax_l.get_position()
            pos_r = ax_r.get_position()

            # Calculate the center-line of the gap
            x_mid = (pos_l.x1 + pos_r.x0) / 2.0

            # We need slashes at every horizontal spine intersection
            # Top and bottom of ax_l, and Top and bottom of ax_r
            y_positions = [pos_l.y0, pos_l.y1]

            for y in y_positions:
                for offset in [-gap/2, gap/2]:
                    # Drawing in Figure Coordinates ensures slopes are identical
                    line = plt.Line2D(
                        [x_mid + offset - dx, x_mid + offset + dx],
                        [y - dy, y + dy],
                        transform=fig.transFigure,
                        color='k',
                        linewidth=1.2,
                        clip_on=False
                    )
                    fig.add_artist(line)
            # Remove the listener so it doesn't redraw/stack lines
            fig.canvas.mpl_disconnect(cid)

        # Use a one-time draw event to place marks accurately
        cid = fig.canvas.mpl_connect('draw_event', _draw_marks)

    # Color scheme
    color_1sigma = '#fcba03'
    color_2sigma = '#fc4103'

    # BAO Band colors
    # We use qualitative colormap (e.g, Set2 or tab10) to distinguish the different bands
    # We exclude red/orange hues to avoid clashing with the model/data
    cmap = plt.get_cmap('Paired')
    band_colors = ['teal', 'steelblue', 'mediumpurple', 'seagreen', 'slategrey']
    # band_colors = ['green', 'purple', 'red']
    band_colors = ['purple', 'green', 'blue', 'fuchsia', 'cyan']
    band_colors = ['#1f78b4', '#33a02c', '#6a3d9a', '#17becf', '#e377c2']
    band_colors = ['#1f78b4', '#33a02c', '#6a3d9a', '#17becf', '#357322', '#e377c2']

    # Helper function to plot bands on any axis
    def plot_bao_bands(ax, add_labels=False):
        # Filter zbands keys to only those present in the current zbao data
        # In case some are cut off by zmin/zmax
        current_zbao = sorted([z for z in zbao if z in zbands])

        for i, zz in enumerate(current_zbao):
            # Cycle colors based on the index of the band
            band_color = cmap(i % 8)
            band_color = band_colors[i % len(band_colors)]

            # Vertical line at exact zbao
            ax.axvline(zz, color=band_color, alpha=0.7, linestyle='-', linewidth=1.0, zorder=-5)

            # Add text label along the line
            if add_labels and zz in z_names:
                ax.text(
                    zz,
                    0.03, # place near bottom (3% up from x-axis)
                    z_names[zz],
                    rotation=90,
                    color=band_color,
                    fontsize=10,
                    ha='right', # aligns text to the left of the line
                    va='bottom',
                    transform=ax.get_xaxis_transform(),
                    zorder=-4,
                )

            # Shaded region
            z_start, z_end = zbands[zz]
            # ax.axvspan(z_start, z_end, alpha=0.15, color=band_color, ec=None, zorder=-10)

            # Special handling for the wide QSO band (1.484) to prevent overlaps
            if abs(zz - 1.484) <= 0.01:
                # use hatching instead of solid fill
                # facecolor none ensures underlying bands show through
                ax.axvspan(
                    z_start,
                    z_end,
                    facecolor='none',
                    edgecolor=band_color,
                    hatch='///',
                    alpha=0.3,
                    zorder=-4
                )
            else:
                # standard solid fill for distinct bands
                ax.axvspan(z_start, z_end, alpha=0.15, color=band_color, ec=None, zorder=-10)

    # Panel 1: Distance Modulus (Top)
    # ax1 = axes[0]

    # zbao bands
    plot_bao_bands(ax1, add_labels=False)

    # Plot model bands (mu_fid + residual)
    ax1.fill_between(z_arr, percentile_arr[1] + mu_fid, percentile_arr[3] + mu_fid,
                     color=color_1sigma, alpha=0.7, zorder=1)  # 1 sigma
    ax1.fill_between(z_arr, percentile_arr[0] + mu_fid, percentile_arr[4] + mu_fid,
                     color=color_2sigma, alpha=0.5, zorder=0)  # 2 sigma
    ax1.plot(z_arr, percentile_arr[2] + mu_fid, 'k-', linewidth=1.5)

    # Overlay SN data points (shifted by M)
    ax1.errorbar(
        z_obs_filtered,
        m_obs_filtered - M,
        dm_obs_filtered,
        fmt='.',
        color='darkred',
        alpha=0.6,
        markersize=3,
        elinewidth=0.5,
        capsize=1,
        label=f'{args.sn_dataset}' if not 'pantheonplus' in args.sn_dataset.lower() else 'Pantheon+'
    )

    ax1.set_ylabel(r'$\mu - 5\log h$', fontsize=16)
    ax1.legend(fontsize=13, loc='upper left')
    ax1.tick_params(labelsize=13)
    # ax1.grid(alpha=0.3)

    # --- Panel 2: Residuals (Bottom) ---
    # ax2 = axes[1]

    # zbao bands
    plot_bao_bands(ax2, add_labels=True)

    ax2.fill_between(z_arr, percentile_arr[1], percentile_arr[3],
                     color=color_1sigma, alpha=0.7, label=r'$1\sigma$ Model', zorder=1)
    ax2.fill_between(z_arr, percentile_arr[0], percentile_arr[4],
                     color=color_2sigma, alpha=0.5, label=r'$2\sigma$ Model', zorder=0)
    ax2.plot(z_arr, percentile_arr[2], 'k-', linewidth=1.5)
    ax2.axhline(0, color='gray', linestyle='--', linewidth=1)
    # overlay SN data points after subtracting mu_fid, only for representation purpose
    # ax2.errorbar(
    #     z_obs_filtered[idx],
    #     m_obs_filtered[idx] - M - mu_theory_at_obs,
    #     dm_obs_filtered[idx],
    #     fmt='.',
    #     color='darkred',
    #     alpha=0.6,
    #     markersize=3,
    #     elinewidth=0.5,
    #     capsize=1,
    # )

    ax2.set_xlabel(r'$z$', fontsize=16)
    ax2.set_ylabel(r'$\mu - \mu_{\rm fid}$', fontsize=16)
    ax2.set_ylim(-0.17224, 0.38379)  # hard-coded to have same scale for all SN samples
    ax2.legend(fontsize=13, loc='upper left')
    ax2.tick_params(labelsize=13)
    # ax2.grid(alpha=0.3)

    # Draw QSO continuation in the right broken-axis panels
    if has_qso_overflow and ax1r is not None:
        current_zbao_sorted = sorted([z for z in zbao if z in zbands])
        qso_idx = next(
            (i for i, z in enumerate(current_zbao_sorted) if abs(z - 1.484) < 0.01),
            None
        )
        if qso_idx is not None:
            qso_color = band_colors[qso_idx % len(band_colors)]
            for axr in (ax1r, ax2r):
                axr.axvspan(
                    args.zmax, qso_zend,
                    facecolor='none', edgecolor=qso_color,
                    hatch='///', alpha=0.3, zorder=-4,
                )
                axr.set_xticks([qso_zend])
                axr.tick_params(labelsize=13)
            ax1r.tick_params(labelbottom=False)
            # ax2r.set_xlabel(r'$z$', fontsize=16)
        add_break_marks(ax1, ax1r)
        add_break_marks(ax2, ax2r)


    # Overall title
    fig.suptitle(
        rf'{args.sn_dataset}: $\Omega_{{m}}={_Om0}$, $H_0={_H0}$, $z_{{\rm ref}}={zref:.2f}$',
        fontsize=14,
        y=0.95
    )

    # Save figure
    output_filename = f"{args.outdir}/2panel_{args.sn_dataset}_{args.zmin:.2f}_{args.zmax:.2f}.pdf"
    plt.savefig(output_filename, bbox_inches='tight')
    print(f"Plot saved: {output_filename}")

    if args.show:
        plt.show()

    plt.close()

if __name__ == '__main__':
    main()

