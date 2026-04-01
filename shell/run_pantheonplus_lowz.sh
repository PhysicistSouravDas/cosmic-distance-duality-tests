#!/bin/zsh
# Run from root directory

SN="PantheonPlus"
CHAIN_DIR="pantheonplus_019_158_0885"
ZMIN=0.19
ZMAX=1.58
H0=100
DATADIR="data3"
PLTOUTDIR="production_plots2"

echo "================================================"
echo "Starting $SN analysis pipeline"
echo "Chain: $CHAIN_DIR"
echo "Redshift range: z = [$ZMIN, $ZMAX]"
echo "================================================"
echo ""

# Step 1: Plot mu and residuals
echo "[Step 1/4] Plotting distance modulus and residuals..."
python3 jla_script.py --chain-dir $CHAIN_DIR --sn-dataset $SN \
    --zmin $ZMIN --zmax $ZMAX --outdir $PLTOUTDIR --h0 $H0
echo "Step 1 complete"
echo ""

# Step 2: Compute ratios
echo "[Step 2/4] Computing distance ratios..."
python3 compute_ratio.py --chain-dir $CHAIN_DIR --zmin $ZMIN --zmax $ZMAX \
    --sn-dataset $SN --outdir $DATADIR --h0 $H0
echo "Step 2 complete"
echo ""

# Step 3: Plot ratios
#
echo "[Skipping Step 3/4]"
# Step 4: 2-panel plot (mu + res)
echo "[Step 4/4] Generating 2-panel paper plot..."
python3 plot_2panel.py --chain-dir $CHAIN_DIR --zmin $ZMIN --zmax $ZMAX \
    --sn-dataset $SN --outdir $PLTOUTDIR --h0 $H0

# Step 5: compute correlation (draw DA)
echo "[Step 5/5] Computing BAO covariance matrix..."
python3 draw_DA.py --chain $CHAIN_DIR --zmin $ZMIN --zmax $ZMAX \
    --outdir $DATADIR --sn-dataset $SN
echo "Step 5 complete"

### # Step 6: Plot correlation matrix
### echo "[Step 6/6] Plotting correlation matrix..."
### python3 compute_chisq_corr_mat.py --sn-dataset $SN --zmin $ZMIN --zmax $ZMAX \
###     --datadir $DATADIR --outdir $PLTOUTDIR
### echo "Step 6 complete"

echo "================================================"
echo "Pipeline complete! Plots saved to: $PLTOUTDIR"
echo "================================================"

