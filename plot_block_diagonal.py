"""
Script to plot a joint block-diagonal correlation matrix for multiple SN datasets.

Usage::

    python3 plot_block_diagonal.py

Author: Sourav Das
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag


def corr_mat_fn(C):
    """
    Computes correlation matrix from covariance matrix C
    """
    corr_mat = np.zeros(C.shape)
    for i in range(len(C)):
        for j in range(len(C[i])):
            corr_mat[i, j] = C[i, j] / np.sqrt(C[i, i] * C[j, j])

    return corr_mat

def main():
    # hard-coded path to required datasets
    datasets = [
        {"name": "JLA", "file": "data2/cov_mat_JLA_0.41_1.03.txt", "zmin": 0.41, "zmax": 1.03},
        {"name": "Pantheon+", "file": "data2/cov_mat_PantheonPlus_0.41_1.58.txt", "zmin": 0.41, "zmax": 1.58},
        {"name": "Union3", "file": "data2/cov_mat_Union3_0.41_1.58.txt", "zmin": 0.41, "zmax": 1.58},
        {"name": "DESY5", "file": "data2/cov_mat_DESY5_0.41_1.03.txt", "zmin": 0.41, "zmax": 1.03},
    ]

    all_zbao = np.array([0.510, 0.706, 0.934, 1.321, 1.484])  # TODO: This can be made automatic instead of hard-code

    corr_matrices = []
    labels = []
    block_sizes = []

    for ds in datasets:
        if not os.path.exists(ds["file"]):
            raise FileNotFoundError(f"Missing {ds['file']}. Please run the pipeline for {ds['name']}.")

        cov = np.loadtxt(ds["file"])
        corr = corr_mat_fn(cov)
        corr_matrices.append(corr)

        # labels for this block
        z_test = all_zbao[(all_zbao >= ds["zmin"]) & (all_zbao <= ds["zmax"]) & (all_zbao != 0.706)]
        for z in z_test:
            # labels.append(rf"{ds['name']} $z={z:.3f}$")
            labels.append(rf"${z:.2f}$")

        block_sizes.append(len(z_test))

    # assembling block diagonal matrix
    # automatically putting them on diagonals and filling the rest with 0
    joint_corr = block_diag(*corr_matrices)

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    cax = ax.imshow(joint_corr, cmap='PuOr_r', vmin=-1, vmax=1)

    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=14)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)

    # rotate tick labels for x-axis by 45 degree
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # text annotations and grid lines
    current_idx = 0
    # for size in block_sizes:
    for ds, size in zip(datasets, block_sizes):
        # draw bounding boxes around non-zero blocks for clarity
        start = current_idx - 0.5
        end = current_idx + size - 0.5

        # box lines
        ax.plot([start, end, end, start, start],
                [start, start, end, end, start],
                color='black', lw=1.5, zorder=10)

        # add dataset name in the empty space above or below the box
        center_x = current_idx + size / 2.0 - 0.5
        if ds["name"] in ["JLA", "Pantheon+"]:
            # below the box (higher y-coordinate)
            ax.text(center_x, end + 0.25, ds["name"], ha="center", va="top", fontsize=15, fontweight='bold', color='black')
        else:
            # above the box (lower y-coordinate)
            ax.text(center_x, start - 0.19, ds["name"], ha="center", va="bottom", fontsize=15, fontweight='bold', color='black')

        # populate text only inside this block
        for i in range(current_idx, current_idx + size):
            for j in range(current_idx, current_idx + size):
                val = joint_corr[i, j]
                text_color = "white" if abs(val) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}",
                        ha="center", va="center", color=text_color, fontsize=10, fontweight='bold')

        current_idx += size

    ax.set_title(r"$\mathcal{R}$ Correlation Matrix", fontsize=18, pad=20)

    outdir = "production_plots"
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, "joint_block_diagonal_corr.pdf")
    plt.savefig(outfile, bbox_inches='tight')
    print(f"Block diagonal plot saved: {outfile}")

if __name__ == "__main__":
    main()

