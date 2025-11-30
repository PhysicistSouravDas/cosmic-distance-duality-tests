import os
import numpy as np
from .base_likelihood.sn_likelihood import SN_Likelihood


class PantheonPlus_Likelihood(SN_Likelihood):
    """
    Likelihood for Pantheon+ (without SH0ES) type Ia supernovae sample.

    Reference
    ---------
    https://arxiv.org/abs/2202.04077
    """

    def init_params(self, ini):
        self.twoscriptmfit = False
        data_file = os.path.normpath(os.path.join(self.path, ini.string("data_file")))
        self._read_data_file(data_file)
        self.covs = {}
        for name in ['mag']:
            self.log.debug('Reading covmat for: %s ' % name)
            self.covs[name] = self._read_covmat(
                os.path.join(self.path, ini.string('%s_covmat_file' % name)))
        self.alphabeta_covmat = False
        self.configure()
        self.inverse_covariance_matrix()
        if not self.use_abs_mag:
            self._marginalize_abs_mag()
        self.marginalize = False

        # custom initialization
        # super().init_params(ini)
        self.estimated_scriptm = 0.0
        self.run_flag = False
        self.mu_fid = []

    def filter_arr(self, zmin, zmax):
        '''
        Redefining this method here for DESY5
        '''
        sort_indx = np.argsort(self.zcmb)
        
        self.zcmb = self.zcmb[sort_indx]
        self.zhel = self.zhel[sort_indx]
        self.mag = self.mag[sort_indx]
        self.mag_err = self.mag_err[sort_indx]
        self.pre_vars = self.pre_vars[sort_indx]

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][sort_indx][:, sort_indx]
        
        # now, finding indices for zmin and zmax value from zcmb array
        # and then slicing everything accordingly
        low_indx, hi_indx = self.find_indices(zmin, zmax)
        print('indices', low_indx, hi_indx)

        self.zcmb = self.zcmb[low_indx : hi_indx + 1]
        self.zhel = self.zhel[low_indx : hi_indx + 1]
        self.mag = self.mag[low_indx : hi_indx + 1]
        self.mag_err = self.mag_err[low_indx : hi_indx + 1]
        self.pre_vars = self.pre_vars[low_indx : hi_indx + 1]

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][low_indx : hi_indx + 1, low_indx : hi_indx + 1]

        self.nsn = len(self.zcmb)

    def _apply_mask(self, zmask):
        for col in self.cols:
            setattr(self, col, getattr(self, col)[zmask])
        for name, cov in self.covs.items():
            self.covs[name] = cov[np.ix_(zmask, zmask)]

    def configure(self):
        self._apply_mask(zmask=self.zcmb > 0.01)
        # self.pre_vars = 0.  # diagonal component
        # Must be an array to survive filter_arr slicing/sorting
        self.pre_vars = np.zeros(len(self.zcmb)) # added after f20c9df commit

    def _read_cols(self, data_file, file_cols, sep=None):
        self.log.debug('Reading %s' % data_file)
        with open(data_file, 'r') as f:
            lines = f.readlines()
            line = lines[0]
            if line.startswith('#'):
                line = line[1:]
            cols = [col.strip().lower() for col in line.split(sep)]
            assert cols[0].isalpha()
            indices = [cols.index(col) for col in file_cols]
            zeros = np.zeros(len(lines) - 1)
            for col in self.cols:
                setattr(self, col, zeros.astype(dtype='f8', copy=True))
            for ix, line in enumerate(lines[1:]):
                vals = [val.strip() for val in line.split(sep)]
                vals = [vals[i] for i in indices]
                for i, (col, val) in enumerate(zip(self.cols, vals)):
                    tmp = getattr(self, col)
                    tmp[ix] = np.asarray(val, dtype=tmp.dtype)
        self.nsn = ix + 1
        self.log.debug('Number of SN read: %s ' % self.nsn)

    def _read_data_file(self, data_file):
        # Added m_b_corr_err_diag mapping to mag_err
        # since this is used in filter_arr in base likelihood
        # but this is redundant since covs are used
        # added after f20c9df commit
        file_cols = ['m_b_corr', 'zhd', 'zhel', 'm_b_corr_err_diag']
        self.cols = ['mag', 'zcmb', 'zhel', 'mag_err']
        self._read_cols(data_file, file_cols)

    def inverse_covariance_matrix(self, *args, **kwargs):
        """
        Override base method to ensure absolute magnitude marginalization
        is re-applied whenever the matrix is re-computed (e.g, after slicing).
        Added after commit f20c9df
        """
        super().inverse_covariance_matrix(*args, **kwargs)
        if not self.use_abs_mag:
            self._marginalize_abs_mag()
        return self.invcov

    def _marginalize_abs_mag(self):
        deriv = np.ones_like(self.mag)[:, None]
        derivp = self.invcov.dot(deriv)
        fisher = deriv.T.dot(derivp)
        self.invcov = self.invcov - derivp.dot(np.linalg.solve(fisher, derivp.T))

    def alpha_beta_logp(self, lumdists, Mb=0., **kwargs):
        if self.invcov is None or self.invcov.shape[0] != self.nsn:
            # custom condition carried from sn_mine_binned_fiducial
            self.inverse_covariance_matrix()

        if self.use_abs_mag:
            estimated_scriptm = Mb + 25
        else:
            estimated_scriptm = 0.
        diffmag = self.mag - lumdists - estimated_scriptm
        self.log.debug('nsn %s', self.nsn)
        self.log.debug('invcovmat %s', self.invcov.shape)
        self.log.debug('prevars %s', self.pre_vars)
        self.log.debug('prevars %s', self.pre_vars.shape)
        return - diffmag.dot(self.invcov).dot(diffmag) / 2.
