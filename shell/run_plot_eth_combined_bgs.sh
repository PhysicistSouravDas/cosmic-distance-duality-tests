#!/bin/zsh
# Run from root directory using `shell/run_plot_eth_combined_bgs.sh`
# BGS-extended version: lowz chains (data3/) + JLA lowz (data2/) + Dovekie (data3/)

JLA="data2/robust_ratios_JLA_0.19_1.03.txt"
PANTHEONPLUS="data3/robust_ratios_PantheonPlus_0.19_1.58.txt"
UNION="data3/robust_ratios_Union3_0.19_1.58.txt"
DES="data3/robust_ratios_DESY5_0.19_1.03.txt"
DOVEKIE="data3/robust_ratios_DES-Dovekie_0.19_1.03.txt"
ZMIN=0.2
ZMAX=1.6
PLTOUTDIR="production_plots2"

echo "================================================"
echo "Plotting BGS-extended Etherington Combined Plot"
echo "================================================"

echo "Plotting JLA data: $JLA"
echo "Plotting Pantheon+ data: $PANTHEONPLUS"
echo "Plotting Union3 data: $UNION"
echo "Plotting DESY5 data: $DES"
echo "Plotting DES-Dovekie data: $DOVEKIE"

python3 plot_eth_combined.py --data-files $JLA $PANTHEONPLUS $UNION \
    $DES $DOVEKIE \
    --zmin $ZMIN --zmax $ZMAX --offset 0.01 \
    --outdir $PLTOUTDIR

echo "Plotting complete and saved to $PLTOUTDIR"

