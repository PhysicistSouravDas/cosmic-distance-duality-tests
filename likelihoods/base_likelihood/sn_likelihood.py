"""
Custom likelihood for supernovae
Inspired from cobaya.likelihoods.base_classes.sn
https://github.com/CobayaSampler/cobaya/blob/master/cobaya/likelihoods/base_classes/sn.py

Author: Alex Conley, Marc Betoule, Antony Lewis, Pablo Lemos
Modified by: Sourav Das

Usage: Use in the likelihood block of the config file, and run using::

    cobaya-run config.yaml

More docstring will be added later.
"""

import numpy as np
import os

from cobaya.log import LoggedError
from cobaya.likelihoods.base_classes import DataSetLikelihood

_twopi = 2 * np.pi
_H0 = 100 # km/s/Mpc
_Om0 = 0.3

class SN_Likelihood(DataSetLikelihood):
    # Data type for aggregated chi2 (case sensitive)
    type = "SN"

    def init_params(self, ini):
        """
        Initialize parameters and load data files.
        """
        self.log.debug('ini', ini)
        self.log.debug('ini_bool', type(ini))

        self.twoscriptmfit = ini.bool('twoscriptmfit')
        if self.twoscriptmfit:
            scriptmcut = ini.float('scriptmcut', 10.)

        assert not ini.float('intrinsicdisp', 0) and not ini.float('intrinsicdisp0', 0)
        if getattr(self, "alpha_beta_names", None) is not None:
            self.alpha_name = self.alpha_beta_names[0]
            self.beta_name = self.alpha_beta_names[1]
        self.pecz = ini.float('pecz', 0.001)
        cols = None
        self.has_third_var = False
        data_file = os.path.normpath(os.path.join(self.path, ini.string("data_file")))
        self.log.debug('Reading %s' % data_file)
        supernovae = {}
        self.names = []
        ix = 0
        with open(data_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if '#' in line:
                    cols = line[1:].split()
                    for rename, new in zip(
                        ['mb', 'color', 'x1', '3rdvar', 'd3rdvar',
                         'cov_m_s', 'cov_m_c', 'cov_s_c'],
                        ['mag', 'colour', 'stretch', 'third_var',
                         'dthird_var', 'cov_mag_stretch',
                         'cov_mag_colour', 'cov_stretch_colour']):
                        if rename in cols:
                            cols[cols.index(rename)] = new
                    self.has_third_var = 'third_var' in cols
                    has_x0_cov = 'cov_s_x0' in cols
                    zeros = np.zeros(len(lines) - 1)  # remove 1 line which is not data
                    self.third_var = zeros.copy()
                    self.dthird_var = zeros.copy()
                    self.set = zeros.copy()
                    for col in cols:
                        setattr(self, col, zeros.copy())
                elif line.strip():
                    if cols is None:
                        raise LoggedError(self.log, 'Data file must have comment header')
                    vals = line.split()
                    # print(f"vals={vals}")
                    for i, (col, val) in enumerate(zip(cols, vals)):
                        # print(col, val, ix)
                        if col == 'name':
                            supernovae[val] = ix
                            self.names.append(val)
                        else:
                            getattr(self, col)[ix] = np.float64(val)
                    ix += 1
        if has_x0_cov:
            sf = -2.5 / (self.x0 * np.log(10))
            self.cov_mag_stretch = self.cov_s_x0 * sf
            self.cov_mag_colour = self.cov_c_x0 * sf

        print(self.set)  # debug

        self.z_var = self.dz ** 2
        self.mag_var = self.dmb ** 2
        self.stretch_var = self.dx1 ** 2
        self.colour_var = self.dcolor ** 2
        self.thirdvar_var = self.dthird_var ** 2
        self.nsn = ix
        self.log.debug('Number of SN read: %s' % self.nsn)
        if self.twoscriptmfit and not self.has_third_var:
            raise LoggedError(
                self.log, 'twoscriptmfit was set but thirdvar information not present'
            )
        if ini.bool('absdist_file'):
            raise LoggedError(self.log, 'absdist_file not supported')
        covmats = [
            'mag', 'stretch', 'colour', 'mag_stretch', 'mag_colour', 'stretch_colour'
        ]
        self.covs = {}
        for name in covmats:
            if ini.bool('has_%s_covmat' % name):
                self.log.debug('Reading covmat for: %s ' % name)
                self.covs[name] = self._read_covmat(
                    os.path.join(self.path, ini.string('%s_covmat_file' % name))
                )
        self.alphabeta_covmat = (len(self.covs.items()) > 1 or
                                 self.covs.get('mag', None) is None)
        self._last_alpha = np.inf
        self._last_beta = np.inf
        self.marginalize = getattr(self, "marginalize", False)
        assert self.covs

        self.run_flag = False
        self.mu_fid = []
        self.estimated_scriptm = []
        # jla_prep
        zfacsq = 25.0 / np.log(10.0) ** 2
        self.pre_vars = self.mag_var + zfacsq * self.pecz ** 2 * (
                (1.0 + self.zcmb) / (self.zcmb * (1 + 0.5 * self.zcmb))) ** 2
        if self.twoscriptmfit:
            A1 = np.zeros(self.nsn)
            A2 = np.zeros(self.nsn)

            A1[self.third_var <= scriptmcut] = 1
            A2[self.third_var > scriptmcut] = 1
            has_A1 = np.any(A1)
            has_A2 = np.any(A2)
            if not has_A1:
                # swap
                A1 = A2
                A2 = np.zeros(self.nsn)
                has_A2 = False
            if not has_A2:
                self.twoscriptmfit = False
            self.A1 = A1
            self.A2 = A2

        if self.marginalize:
            self.step_width_alpha = self.marginalize_params['step_width_alpha']
            self.step_width_beta = self.marginalize_params['step_width_beta']
            _marge_steps = self.marginalize_params['marge_steps']
            self.alpha_grid = np.empty((2 * _marge_steps + 1) ** 2)
            self.beta_grid = self.alpha_grid.copy()
            _int_points = 0
            for alpha_i in range(-_marge_steps, _marge_steps + 1):
                for beta_i in range(-_marge_steps, _marge_steps + 1):
                    if alpha_i ** 2 + beta_i ** 2 <= _marge_steps ** 2:
                        self.alpha_grid[_int_points] = (
                                self.marginalize_params['alpha_centre'] +
                                alpha_i * self.step_width_alpha)
                        self.beta_grid[_int_points] = (
                                self.marginalize_params['beta_centre'] +
                                beta_i * self.step_width_beta)
                        _int_points += 1
            self.log.debug('Marginalizing alpha, beta over %s points' % _int_points)
            self.marge_grid = np.empty(_int_points)
            self.int_points = _int_points
            self.alpha_grid = self.alpha_grid[:_int_points]
            self.beta_grid = self.beta_grid[:_int_points]
            self.invcovs = np.empty(_int_points, dtype=object)
            if self.precompute_covmat:
                for i, (alpha, beta) in enumerate(zip(self.alpha_grid, self.beta_grid)):
                    self.invcovs[i] = self.inverse_covariance_matrix(alpha, beta)
        elif not self.alphabeta_covmat:
            self.inverse_covariance_matrix()

    def find_indices_old(self, vmin, vmax):
        """
        Find the indices from zarr provided vmin, vmax.
        If not provided, then returns 0, len(zarr).
        This implementation is the original method (slightly ill behaved at boundaries),
        which worked otherwise, but it is replaced with cleaner and bug free
        implementation by `find_indices()`.
        """
        zarr = self.zcmb  # assuming zcmb is sorted
        low_indx, hi_indx = 0, len(zarr) - 1

        if vmin is None: return low_indx, hi_indx
        # finding lower index
        for indx, zval in enumerate(zarr):
            if zval >= vmin:
                low_indx = indx# - 1
                break

        # finding upper index
        for indx, zval in enumerate(zarr):
            if zval < vmax:
                hi_indx = indx
            elif zval >= vmax: break

        return low_indx, hi_indx

    def find_indices(self, vmin, vmax):
        """
        Find indices from zarr provided vmin, vmax.
        If vmin, vmax not provided, returns 0, len(zarr).
        To check: Whether vmin, vmax are ever None. Is that use case needed?
        """
        zarr = self.zcmb  # assuming it's sorted
        sort_idx = np.argsort(zarr)
        # even if zarr is not sorted, sort_idx will take care
        # if sorted, then also will keep it sorted

        if vmin is None:
            low_indx = 0
        else:
            low_indx = np.searchsorted(zarr, vmin, side='left', sorter=sort_idx)

        if vmax is None:
            hi_indx = len(zarr) - 1
        else:
            hi_indx = np.searchsorted(zarr, vmax, side='right', sorter=sort_idx) - 1

        return low_indx, hi_indx

    def filter_arr(self, zmin, zmax):
        """
        Splice all arrays for self from zmin to zmax, including 2d arrays
        First step: sorting according to zcmb
        Second step: slicing from zmin to zmax
        """

        sort_indx = np.argsort(self.zcmb)
        # jla data headers
        # zcmb zhel dz mb dmb x1 dx1 color dcolor 3rdvar d3rdvar cov_m_s cov_m_c cov_s_c set
        # using the renamed attributes

        self.zcmb = self.zcmb[sort_indx]
        self.zhel = self.zhel[sort_indx]
        self.dz = self.dz[sort_indx]
        self.mag = self.mag[sort_indx]
        self.dmb = self.dmb[sort_indx]
        self.stretch = self.stretch[sort_indx]
        self.dx1 = self.dx1[sort_indx]
        self.colour = self.colour[sort_indx]
        self.dcolor = self.dcolor[sort_indx]
        self.third_var = self.third_var[sort_indx]
        self.dthird_var = self.dthird_var[sort_indx]
        self.cov_mag_stretch = self.cov_mag_stretch[sort_indx]
        self.cov_mag_colour = self.cov_mag_colour[sort_indx]
        self.cov_stretch_colour = self.cov_stretch_colour[sort_indx]
        self.set = self.set[sort_indx]

        self.pre_vars = self.pre_vars[sort_indx]

        if self.twoscriptmfit:
            self.A1 = self.A1[sort_indx]
            self.A2 = self.A2[sort_indx]

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][sort_indx][:, sort_indx]

        # now, finding indices for zmin and zmax value from zcmb array
        # and then slicing everything accordingly
        low_indx, hi_indx = self.find_indices(zmin, zmax)
        print('indices', low_indx, hi_indx)
        print(f"No. of SNe in range: {hi_indx - low_indx + 1}")
        # print(f"z range in data: [{self.zcmb[530]}, {self.zcmb[734]}]")
        print(f"Requested range: [{zmin}, {zmax}]")
        # trim everything now
        self.zcmb = self.zcmb[low_indx : hi_indx+1]
        self.zhel = self.zhel[low_indx : hi_indx+1]
        self.dz = self.dz[low_indx : hi_indx+1]
        self.mag = self.mag[low_indx : hi_indx+1]
        self.dmb = self.dmb[low_indx : hi_indx+1]
        self.stretch = self.stretch[low_indx : hi_indx+1]
        self.dx1 = self.dx1[low_indx : hi_indx+1]
        self.colour = self.colour[low_indx : hi_indx+1]
        self.dcolor = self.dcolor[low_indx : hi_indx+1]
        self.third_var = self.third_var[low_indx : hi_indx+1]
        self.dthird_var = self.dthird_var[low_indx : hi_indx+1]
        self.cov_mag_stretch = self.cov_mag_stretch[low_indx : hi_indx+1]
        self.cov_mag_colour = self.cov_mag_colour[low_indx : hi_indx+1]
        self.cov_stretch_colour = self.cov_stretch_colour[low_indx : hi_indx+1]
        self.set = self.set[low_indx : hi_indx+1]
        self.pre_vars = self.pre_vars[low_indx : hi_indx+1]

        if self.twoscriptmfit:
            self.A1 = self.A1[low_indx : hi_indx+1]
            self.A2 = self.A2[low_indx : hi_indx+1]

        self.z_var = self.dz ** 2
        self.mag_var = self.dmb ** 2
        self.stretch_var = self.dx1 ** 2
        self.colour_var = self.dcolor ** 2
        self.thirdvar_var = self.dthird_var ** 2

        for key in self.covs.keys():
            self.covs[key] = self.covs[key][low_indx : hi_indx+1, low_indx : hi_indx+1]

        self.nsn = len(self.zcmb)  # no of SN

        return None

    def get_requirements(self):
        """
        State requirements to the theory code
        """
        reqs = {}
        if self.use_abs_mag:
            reqs["Mb"] = None
        return reqs

    def _read_covmat(self, filename):
        # cov = np.loadtxt(filename)
        # work-around for Dovekie covariance matrix
        # Dovekie covmat provides only triangular matrix instead of full covmat
        if filename.endswith('.npz'):
            npz_file = np.load(filename)
            cov_1d = npz_file['cov']
            n = self.nsn
            # check if it is a packed symmetric triangular array: n(n+1)/2
            if cov_1d.size == n*(n+1)//2:
                cov = np.zeros((n, n), dtype=cov_1d.dtype)
                i, j = np.triu_indices(n)
                cov[i, j] = cov_1d
                cov[j, i] = cov_1d  # mirror to the lower triangle
            elif cov_1d.size == n*n:
                cov = cov_1d.reshape((n, n))
            else:
                raise ValueError(f"Covariance array size {cov_1d.size} does not match expected size for nsn={n}")

            if 'inv' in filename.lower():
                cov = np.linalg.inv(cov)
            self.is_total_cov = True
        else:
            cov = np.loadtxt(filename)
            self.is_total_cov = False
        if np.isscalar(cov[0]) and cov[0] ** 2 + 1 == len(cov):
            cov = cov[1:]
        return cov.reshape((self.nsn, self.nsn))

    def inverse_covariance_matrix(self, alpha=0, beta=0):
        if 'mag' in self.covs:
            invcovmat = self.covs['mag'].copy()
        else:
            invcovmat = 0
        # if self.alphabeta_covmat:
        if getattr(self, 'is_total_cov', False):
            delta = 0.0
        elif self.alphabeta_covmat:
            if np.isclose(alpha, self._last_alpha) and np.isclose(beta, self._last_beta):
                return self.invcov
            self._last_alpha = alpha
            self._last_beta = beta
            alphasq = alpha * alpha
            betasq = beta * beta
            alphabeta = alpha * beta
            if 'stretch' in self.covs:
                invcovmat += alphasq * self.covs['stretch']
            if 'colour' in self.covs:
                invcovmat += betasq * self.covs['colour']
            if 'mag_stretch' in self.covs:
                invcovmat += 2 * alpha * self.covs['mag_stretch']
            if 'mag_colour' in self.covs:
                invcovmat -= 2 * beta * self.covs['mag_colour']
            if 'stretch_colour' in self.covs:
                invcovmat -= 2 * alphabeta * self.covs['stretch_colour']
            delta = (self.pre_vars + alphasq * self.stretch_var +
                     betasq * self.colour_var + 2.0 * alpha * self.cov_mag_stretch +
                     -2.0 * beta * self.cov_mag_colour +
                     -2.0 * alphabeta * self.cov_stretch_colour)
        else:
            delta = self.pre_vars
        np.fill_diagonal(invcovmat, invcovmat.diagonal() + delta)
        self.invcov = np.linalg.inv(invcovmat)
        return self.invcov

    def alpha_beta_logp(self, lumdists, alpha=0, beta=0, Mb=0, invcovmat=None):
        if self.alphabeta_covmat:
            if self.use_abs_mag:
                self.log.warning("You seem to be using JLA with the absolute magnitude "
                                 "module. JLA uses a different calibration, the Mb "
                                 "module only works with Pantheon SNe!")
                estimated_scriptm = Mb + 25
            else:
                alphasq = alpha * alpha
                betasq = beta * beta
                alphabeta = alpha * beta
                invvars = 1.0 / (self.pre_vars + alphasq * self.stretch_var +
                                 betasq * self.colour_var +
                                 2.0 * alpha * self.cov_mag_stretch -
                                 2.0 * beta * self.cov_mag_colour -
                                 2.0 * alphabeta * self.cov_stretch_colour)
                wtval = np.sum(invvars)
                estimated_scriptm = np.sum((self.mag - lumdists) * invvars) / wtval
                # print('estimated_scriptm', estimated_scriptm)
                # f = open('/Users/physicistsouravdas/Public/Dev/Grad_school_project2/eth/etherington/binned_data_fiducial/scriptm.txt', mode='a')
                # f.write(f'{estimated_scriptm}\n')
                # f.close()
                # print(lumdists)
                # input()
            diffmag = (self.mag - lumdists + alpha * self.stretch -
                       beta * self.colour - estimated_scriptm)
            if invcovmat is None:
                invcovmat = self.inverse_covariance_matrix(alpha, beta)
        else:
            if invcovmat is None or invcovmat.shape[0] != self.nsn:
                # this trims the invcovmat if self.alphabeta_covmat is False
                # the below function call sets self.invcov value
                invcovmat = self.inverse_covariance_matrix()
            if self.use_abs_mag:
                estimated_scriptm = Mb + 25
            else:
                invvars = 1.0 / self.pre_vars
                wtval = np.sum(invvars)
                estimated_scriptm = np.sum((self.mag - lumdists) * invvars) / wtval
                self.log.info('estimated_scriptm: %s', estimated_scriptm)
            diffmag = self.mag - lumdists - estimated_scriptm
            # invcovmat = self.invcov
            # above line is redundant because invcovmat is set ~7-8 lines above

        invvars = invcovmat.dot(diffmag)
        amarg_A = invvars.dot(diffmag)
        self.estimated_scriptm = estimated_scriptm

        if self.twoscriptmfit:
            # could simplify this..
            amarg_B = invvars.dot(self.A1)
            amarg_C = invvars.dot(self.A2)
            invvars = invcovmat.dot(self.A1)
            amarg_D = invvars.dot(self.A2)
            amarg_E = invvars.dot(self.A1)
            invvars = invcovmat.dot(self.A2)
            amarg_F = invvars.dot(self.A2)
            tempG = amarg_F - amarg_D * amarg_D / amarg_E
            assert tempG >= 0
            if self.use_abs_mag:
                chi2 = amarg_A + np.log(amarg_E / _twopi) + np.log(tempG / _twopi)
            else:
                chi2 = (amarg_A + np.log(amarg_E / _twopi) +
                        np.log(tempG / _twopi) - amarg_C * amarg_C / tempG -
                        amarg_B * amarg_B * amarg_F / (amarg_E * tempG) +
                        2.0 * amarg_B * amarg_C * amarg_D / (amarg_E * tempG))
        else:
            amarg_B = np.sum(invvars)
            amarg_E = np.sum(invcovmat)
            if self.use_abs_mag:
                chi2 = amarg_A + np.log(amarg_E / _twopi)
            else:
                chi2 = amarg_A + np.log(amarg_E / _twopi) - amarg_B ** 2 / amarg_E

        # RIGHT BEFORE RETURN
        print(f"=== CHI² COMPONENTS ===")
        print(f"amarg_A = {amarg_A:.6f}")
        print(f"amarg_B = {amarg_B:.6f}")
        print(f"amarg_E = {amarg_E:.6f}")
        print(f"chi2 = {chi2:.6f}")
        print(f"logp = {-chi2/2:.6f}")
        # input("alpha_beta_logp will return")
        return - chi2 / 2

    # calc_fid_model = True  # flag to compute fiducial model
    def compute_mu_fid(self, cosmo_pars, zmin, zmax, num_points):
        """
        Calculate fiducial mu (distance modulus) using some cosmological model.
        Input:
            cosmo_pars (arr, tuple): [Omega_m, Omega_r, Omega_l, H0]
            zmin (float): min z value to compute mu
            zmax (float): max z value to compute mu
            num_points (int): number of points to create the grid for
        Output:
            mu_fid (arr): fiducial mu at different z
        Replaced with `compute_mu_fid_astropy()`
        """
        Omega_m, Omega_r, Omega_l, H0 = cosmo_pars

        universe = Cosmology(Omega_m, Omega_r, Omega_l, H0)
        zarr = np.linspace(zmin, zmax, num_points)
        chi_of_a = universe.chi_of_a(universe.aofz(zarr))
        lum_dist = universe.lum_distance(chi_of_a, c/universe.H0, zarr)

        self.mu_fid = 5*np.log10(lum_dist) + 25

        return None

    def compute_mu_fid_astropy(self, H0, Om0, zmin, zmax, num_points):
        """
        Calculates fiducial mu (distance modulus) using astropy.
        """
        from astropy.cosmology import FlatLambdaCDM

        universe = FlatLambdaCDM(H0=H0, Om0=Om0)
        # zarr = np.linspace(zmin, zmax, num_points)  # buggy line, must never use this
        zarr = self.zcmb
        err_msg = f"Number of SNe in data ({zarr.size}) does not match \
            expected num_points ({num_points}) within {zmin}, {zmax}"
        assert zarr.size == num_points, err_msg  # show error if check is not valid
        lum_dist = universe.luminosity_distance(zarr).value

        self.mu_fid = 5*np.log10(lum_dist) + 25

        return None

    def get_simple_lumdist(self, z, a, b, c, zref):

        # if calc_fid_model:
        #     mu_fid = compute_mu_fid([0.3, 8e-5, 0.7, 70], )
        #     # once calculated, dont' calculate it again and again
        #     calc_fid_model = False
        # mu = mu0 + a*(z-zref) + b*(z-zref)**2  #  messed up convention
        # new model to fit
        if c is not None:
            # only fit cubic polynomial if 'c_sn' is provided in the config file
            delta_mu = c*(z-zref) + b*(z-zref)**2 + a*(z-zref)**3
        else:
            delta_mu = b*(z-zref) + a*(z-zref)**2
        mu = delta_mu + self.mu_fid
        # mu = mu0 + b*(z-zref) + a*(z-zref)**2
        # dL = 10**((mu-25)/5)  # in Mpc
        # dL = 10**((mu)/5)  # in 10 pc
        return mu

    # def print_arg(self, z_bin):
    #     return z_bin

    # self.run_flag = False
    # def logp(self, *args, **params_values):
    def logp(self, **params_values):
        params_values['_derived']['estimated_scriptm'] = self.estimated_scriptm
        print(f"params_values: {params_values}")  # debug: seeing how parameter values are getting passed
        # print(f"params_values_derived: {params_values.get('_derived')}")
        # self.estimated_scriptm = params_values.get('_derived').get('estimated_scriptm')
        z_min = params_values.get('z_min')
        z_max = params_values.get('z_max')
        print(f'z_min: {z_min}')
        print(f'z_max: {z_max}')
        self.z_min = z_min
        self.z_max = z_max

        if not self.run_flag:
            self.filter_arr(z_min, z_max)
            self.run_flag = True

            # also calculate the fiducial model
            # storing the value in mu_fid
            # self.compute_mu_fid([0.3, 8e-5, 0.7, 70], z_min, z_max, self.nsn)
            # self.compute_mu_fid([0.18058395, 8e-5, 0.53096642, 70], z_min, z_max, self.nsn)
            self.compute_mu_fid_astropy(_H0, _Om0, z_min, z_max, self.nsn)

            # NEW DEBUG STATEMENTS
            print(f"=== AFTER FILTERING ===")
            print(f"nsn = {self.nsn}")
            print(f"zcmb range: [{self.zcmb.min():.6f}, {self.zcmb.max():.6f}]")
            print(f"mag range: [{self.mag.min():.6f}, {self.mag.max():.6f}]")
            print(f"mu_fid range: [{self.mu_fid.min():.6f}, {self.mu_fid.max():.6f}]")
            print(f"Covariance matrix shape: {self.invcov.shape if hasattr(self, 'invcov') else 'Not computed'}")
            for key, cov in self.covs.items():
                print(f"  covs['{key}'].shape = {cov.shape}")
            # input("Press enter")
        # input() # debug statement waiting for enter key
        # if args: return None
        # print('z_bin', params_values.get('z_bin'))  # debug
        # z_bin = params_values.get('z_bin')
        # print(self.print_arg(z_bin))
        # input()
        a_sn = params_values.get('a_sn')
        b_sn = params_values.get('b_sn')
        c_sn = params_values.get('c_sn', None)
        # mu0_sn = params_values.get('mu0_sn')
        zref_sn = params_values.get('zref_sn')

        lumdists = self.get_simple_lumdist(self.zcmb, a_sn, b_sn, c_sn, zref_sn)
        # angular_diameter_distances = \
        #     self.provider.get_angular_diameter_distance(self.zcmb)
        # lumdists = (5 * np.log10((1 + self.zhel) * (1 + self.zcmb) *
        #                          angular_diameter_distances))

        if self.use_abs_mag:
            Mb = params_values.get('Mb', None)
        else:
            Mb = 0
        if self.marginalize:
            # Should parallelize this loop
            for i in range(self.int_points):
                self.marge_grid[i] = - self.alpha_beta_logp(
                    lumdists, self.alpha_grid[i],
                    self.beta_grid[i], Mb,
                    invcovmat=self.invcovs[i])
            grid_best = np.min(self.marge_grid)
            return - grid_best + np.log(
                np.sum(np.exp(- self.marge_grid[self.marge_grid != np.inf] + grid_best)) *
                self.step_width_alpha * self.step_width_beta)
        else:
            # print('running else')
            if self.alphabeta_covmat:
                # print('alphabeta_covmat')
                return self.alpha_beta_logp(lumdists, params_values[self.alpha_name],
                                            params_values[self.beta_name], Mb)
            else:
                # print('not alphabeta_covmat')
                return self.alpha_beta_logp(lumdists, Mb=Mb)

    # def get_estimated_scriptm(self):
    #     return self.estimated_scriptm

    @classmethod
    def get_file_base_name(cls) -> str:
        return cls.__dict__.get('file_base_name') or cls.__name__.lower()

