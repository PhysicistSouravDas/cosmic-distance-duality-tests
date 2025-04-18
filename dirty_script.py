


dA_ratios, dA_ratios_err = calc_dL_ratio(
                    df[dist].values[ii],
                    df[dist].values[jj],
                    err[ii], err[jj],
                    df[z_red].values[ii], df[z_red].values[jj]
                )
dA_ratios_model = my_model.luminosity_distance(df[z_red].values[jj])/my_model.luminosity_distance(df[z_red].values[ii])