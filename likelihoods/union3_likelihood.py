from .pantheonplus_likelihood import PantheonPlus_Likelihood

class Union3_Likelihood(PantheonPlus_Likelihood):
    """
    Likelihood for Union3 type Ia supernovae sample.
    """

    def _read_data_file(self, data_file):
        # We map the text file columns to the internal names
        # Union3 has: zcmb, zhel, mb, dmb
        file_cols = ['zcmb', 'zhel', 'mb', 'dmb']
        self.cols = ['zcmb', 'zhel', 'mag', 'mag_err']
        self._read_cols(data_file, file_cols, sep=None) # sep=None handles whitespace automatically

