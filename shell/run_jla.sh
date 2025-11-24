#!/bin/zsh
# Run from root directory

SN="JLA"
CHAIN_DIR="jla_041_103_072_version1"
ZMIN=0.41
ZMAX=1.03
DATADIR="data2"
PLTOUTDIR="production_plots"

echo "================================================"
echo "Starting JLA analysis pipeline"
echo "Chain: $CHAIN_DIR"
echo "Redshift range: z = [$ZMIN, $ZMAX]"
echo "================================================"
echo ""

# Step 1: Plot mu and residuals
echo "[Step 1/4] Plotting distance modulus and residuals..."
python3 jla_script.py --chain-dir $CHAIN_DIR --sn-dataset $SN \
    --zmin 0.41 --zmax 1.03 --outdir production_plots
echo "Step 1 complete"
echo ""

# Step 2: Compute ratios
echo "[Step 2/4] Computing distance ratios..."
python3 compute_ratio_jla.py --chain-dir $CHAIN_DIR --zmin $ZMIN --zmax $ZMAX \
    --sn-dataset $SN --outdir $DATADIR
echo "Step 2 complete"
echo ""

# Step 3: Plot ratios
#
echo "[Skipping Step 3/4]"
# Step 4: 3-panel plot
#
echo "[Skipping Step 4/4]"
# Step 5: compute correlation (draw DA)
#
echo "================================================"
echo "Pipeline complete! Plots saved to: $PLTOUTDIR"
echo "================================================"

