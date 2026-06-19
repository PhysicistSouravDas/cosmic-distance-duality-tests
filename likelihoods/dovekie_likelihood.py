import numpy as np
from .pantheonplus_likelihood import PantheonPlus_Likelihood


class Dovekie_Likelihood(PantheonPlus_Likelihood):
    """
    Likelihood for DES-Dovekie type Ia supernovae sample.

    Reference
    ---------
    https://arxiv.org/pdf/2511.07517
    """

    def configure(self):
        # Dovekie splits the error into stat, vpec, and sys.
        # we add them in quadrature to get the total diagonal variance.
        # self.pre_vars = self.mag_err ** 2  # this is for desy5
        self.pre_vars = self.mag_err_stat**2 + self.mag_err_vpec**2 + self.mag_err_sys**2

    def _read_data_file(self, data_file):
        # map the exact CSV column headers to internal class attributes
        file_cols = ['zhd', 'zhel', 'mu', 'muerr', 'muerr_vpec', 'muerr_sys']
        self.cols = ['zcmb', 'zhel', 'mag', 'mag_err_stat', 'mag_err_vpec', 'mag_err_sys']
        self._read_cols(data_file, file_cols, sep=',')

    def filter_arr(self, zmin, zmax):
        """
        Overrides the PantheonPlus filter_arr to slice Dovekie's unique error columns.
        """
        sort_indx = np.argsort(self.zcmb)

        # sort all components
        self.zcmb = self.zcmb[sort_indx]
        self.zhel = self.zhel[sort_indx]
        self.mag = self.mag[sort_indx]
        self.mag_err_stat = self.mag_err_stat[sort_indx]
        self.mag_err_vpec = self.mag_err_vpec[sort_indx]
        self.mag_err_sys = self.mag_err_sys[sort_indx]
        self.pre_vars = self.pre_vars[sort_indx]

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][sort_indx][:, sort_indx]

        # find indices for slicing
        low_indx, hi_indx = self.find_indices(zmin, zmax)
        self.log.info(f"Filtering indices: {low_indx} to {hi_indx}")

        # slice all components
        self.zcmb = self.zcmb[low_indx : hi_indx + 1]
        self.zhel = self.zhel[low_indx : hi_indx + 1]
        self.mag = self.mag[low_indx : hi_indx + 1]
        self.mag_err_stat = self.mag_err_stat[low_indx : hi_indx + 1]
        self.mag_err_vpec = self.mag_err_vpec[low_indx : hi_indx + 1]
        self.mag_err_sys = self.mag_err_sys[low_indx : hi_indx + 1]
        self.pre_vars = self.pre_vars[low_indx : hi_indx + 1]

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][low_indx : hi_indx + 1, low_indx : hi_indx + 1]

        self.nsn = len(self.zcmb)

