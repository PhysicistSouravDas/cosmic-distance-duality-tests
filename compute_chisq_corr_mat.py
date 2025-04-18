"""
This script uses results from draw_DA.py
"""

import numpy as np
import matplotlib.pyplot as plt

def corr_mat_fn(C):
    """
    computes correlation matrix (diagonal)
    """
    corr_mat = np.zeros(C.shape)
    for i in range(len(C)):
        for j in range(len(C[i])):
            corr_mat[i, j] = C[i, j]/np.sqrt(C[i, i]*C[j, j])
    
    return corr_mat

corr_mat = np.loadtxt('corr_mat_draw_DA.txt')
print(corr_mat)
C = corr_mat_fn(corr_mat)
print(C)
# put labels on the plot
plt.imshow(C, cmap='PuOr_r', vmin=-1, vmax=1)
plt.colorbar()
plt.show()

