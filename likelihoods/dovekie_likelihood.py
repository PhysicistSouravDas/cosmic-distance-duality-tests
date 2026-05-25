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

