#!/bin/zsh
# Run from root directory using `shell/run_plot_eth_combined.sh`

JLA="data2/robust_ratios_JLA_0.41_1.03.txt"
PANTHEONPLUS="data2/robust_ratios_PantheonPlus_0.41_1.58.txt"
UNION="data2/robust_ratios_Union3_0.41_1.58.txt"
DES="data2/robust_ratios_DESY5_0.41_1.03.txt"
DOVEKIE="data2/robust_ratios_DES-Dovekie_0.41_1.03.txt"
ZMIN=0.4
ZMAX=1.6
PLTOUTDIR="production_plots_des_vs_dovekie"

echo "================================================"
echo "Plotting Etherington Combined Plot"
echo "================================================"

echo "Plotting JLA data: $JLA"
echo "Plotting Pantheon+ data: $PANTHEONPLUS"
echo "Plotting Unioin3 data: $UNION"
echo "Plotting DESY5 data: $DES"
echo "Plotting DES-Dovekie data: $DOVEKIE"

python3 plot_eth_combined.py --data-files $JLA $PANTHEONPLUS $UNION \
    $DES $DOVEKIE \
    --zmin $ZMIN --zmax $ZMAX --offset 0.01 \
    --outdir $PLTOUTDIR

echo "Plotting complete and saved to $PLTOUTDIR"

