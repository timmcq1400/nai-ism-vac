#!/usr/bin/env python3

import sys

sys.path.insert(0,'../')

import os
import numpy as np
from astropy.table import Table
from astropy.io import fits
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, leastsq, least_squares
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as const
from extinction import fitzpatrick99, apply, remove
from uncertainties.unumpy import uarray as unc
from uncertainties import unumpy, ufloat
from specutils import Spectrum1D, SpectralRegion
from specutils.analysis import equivalent_width
from specutils.spectra import SpectralRegion
from astropy.nddata import StdDevUncertainty
from astropy.coordinates import SkyCoord
from gaia import get_gaia
from specutils.manipulation import extract_region
import warnings
from tqdm import tqdm
import glob
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
warnings.filterwarnings("ignore")

read_name = 'BOSS_sources_daily.fits'


plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['font.size'] = 20

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)

mastars = fits.open('../MASTAR_data_NaI.fits')
mastars_flux_array_noninterp = mastars[2].data
mastars_wave = mastars[1].data
mastars_av = mastars[6].data

def interpolate_mastar_flux(boss_wave):
    interp = interp1d(mastars_wave, mastars_flux_array_noninterp, bounds_error=False, fill_value='extrapolate')
    return interp(boss_wave)

def find_closest(boss_sources,boss_index):
    boss_teff = [boss_sources[boss_index]['XCSAO_TEFF'], boss_sources[boss_index]['XCSAO_ETEFF']]
    boss_logg = [boss_sources[boss_index]['XCSAO_LOGG'], boss_sources[boss_index]['XCSAO_ELOGG']]
    boss_feh = [boss_sources[boss_index]['XCSAO_FEH'], boss_sources[boss_index]['XCSAO_EFEH']]
    
    mastars_teff, mastars_logg, mastars_feh, mastars_av = mastars[3].data, mastars[4].data, mastars[5].data, mastars[6].data
    phi = (((boss_teff[0] - mastars_teff[0]) / np.sqrt(boss_teff[1]**2 + mastars_teff[1]**2))**2 +
       ((boss_logg[0] - mastars_logg[0]) / np.sqrt(boss_logg[1]**2 + mastars_logg[1]**2))**2 +
       ((boss_feh[0] - mastars_feh[0]) / np.sqrt(boss_feh[1]**2 + mastars_feh[1]**2))**2)
    #closest_indices = np.where(phi < 0.1)[0]
    closest_indices = np.where(phi < 1)[0]
    return closest_indices,np.array(phi[closest_indices])

def fit_func(av, boss_wave, boss_flux, mastars_flux_deredd):
    mastars_flux_redd = mastars_flux_deredd * 10**(-0.4 * fitzpatrick99(boss_wave, av, 3.1))
    scale_factor = np.dot(boss_flux, mastars_flux_redd) / np.dot(mastars_flux_redd, mastars_flux_redd)
    scaled_mastars_flux = mastars_flux_redd * scale_factor
    return scaled_mastars_flux - boss_flux

def best_fit(boss_sources, boss_index,boss_wave,mastars_flux_array,mastars_sig_array,plot=False, savefig=False):
    try:
        fieldstr, mjd, spec_file = str(boss_sources['FIELD'][boss_index]), boss_sources['MJD'][boss_index], boss_sources['SPEC_FILE'][boss_index]
        spectra_file_path = f'/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/v6_2_0/spectra/daily/full/*{fieldstr[0:2]}*/*{fieldstr}*/*{mjd}*/{spec_file}'
        spectra_file_path = glob.glob(spectra_file_path)[0]
        boss_image = Table.read(spectra_file_path, hdu=1, unit_parse_strict='silent')
    except Exception:
        return None, None, None, None, None, None

    boss_D = np.nan
    
    boss_rv = boss_sources['XCSAO_RV'][boss_index] * (u.km/u.s)
    boss_wave = (10 ** boss_image['LOGLAM']).astype(float).value[300:-300]
    c_speed = const.c.to(u.km/u.s)
    z = boss_rv / c_speed
    boss_wave = boss_wave / (1 + z)

    boss_flux = (boss_image['FLUX']).astype(float).value[300:-300]
    
    if all(value == 0 for value in boss_flux):
        return None, None, None, None, None, None
    
    boss_sig = (np.sqrt(1 / boss_image['IVAR'])).astype(float).value[300:-300]
    boss_wave,boss_flux,boss_sig = rebin_data(boss_wave, boss_flux, boss_sig, 1)
    mastars_indices,phi = find_closest(boss_sources,boss_index)
    if len(mastars_indices) == 0:
        return None, None, None, None, None, None

    best_av = None
    best_av_unc = None
    best_chi2 = np.inf
    best_mastars_index = None
    best_mastars_phi = None

    for k,mastars_index in enumerate(mastars_indices):
        mastars_flux = mastars_flux_array[mastars_index]
        mastars_flux_deredd = mastars_flux * 10**(0.4 * fitzpatrick99(boss_wave, mastars_av[0][mastars_index], 3.1))
        
        result = least_squares(fit_func, 0.2, bounds=(0, np.inf), args=(boss_wave, boss_flux, mastars_flux_deredd))
        fit_av = result.x[0]

        jacobian = result.jac
        cov_matrix = np.linalg.inv(jacobian.T @ jacobian)
        fit_av_unc = np.sqrt(np.diag(cov_matrix))[0]

        chi2 = np.sum(((fit_func(fit_av, boss_wave, boss_flux, mastars_flux_deredd)) / boss_sig) ** 2)

        if chi2 < best_chi2:
            best_chi2 = chi2
            best_av = fit_av
            best_av_unc = fit_av_unc
            best_mastars_index = mastars_index
            best_mastars_phi = phi[k]
    
    best_red_chi2 = best_chi2 / (len(boss_wave) - 1)
    
    best_av_with_unc = ufloat(best_av, best_av_unc)
    
    best_boss = unc(np.array(boss_flux), np.array(boss_sig))
    best_mastars = unc(np.array(mastars_flux_array[best_mastars_index]), np.array(mastars_sig_array[mastars_index]))
    best_mastars_deredd = best_mastars * 10**(0.4 * fitzpatrick99(boss_wave, mastars_av[0][best_mastars_index], 3.1))
    best_mastars_redd = best_mastars_deredd * 10**(-0.4 * fitzpatrick99(boss_wave, best_av, 3.1))
    
    scale_factor = (np.dot(unumpy.nominal_values(best_boss), unumpy.nominal_values(best_mastars_redd)) 
                    / np.dot(unumpy.nominal_values(best_mastars_redd), unumpy.nominal_values(best_mastars_redd)))
    scaled_best_mastars_redd = best_mastars_redd * scale_factor
    
    ###### estimate continuum
    exclude_ranges = [(3880,3980)] 
    
 


    continuum_boss = continuum_fit(boss_wave.value, unumpy.nominal_values(best_boss),
                                   exclude_ranges, poly_order=10, filter_size=100, final_smooth=101)
    continuum_mastars = continuum_fit(boss_wave.value, unumpy.nominal_values(scaled_best_mastars_redd),
                                      exclude_ranges, poly_order=10, filter_size=100, final_smooth=101)
    
    

   
    if plot:
        rv_star = boss_sources['XCSAO_RV'][boss_index] * (u.km/u.s)
        rv_sc = 115 * (u.km/u.s)

        wave_star = boss_wave + ((rv_star / const.c) * boss_wave * u.AA).to(u.AA).value
        wave_sc = boss_wave + ((rv_sc / const.c) * boss_wave * u.AA).to(u.AA).value

        lam_3933 = 3934.7770 * u.AA
        lam_5891 = 5891.5833 * u.AA

        lam_3933_sc = (lam_3933 + (rv_sc / const.c) * lam_3933).value
        lam_3933_star = (lam_3933 + (rv_star / const.c) * lam_3933).value

        lam_5891_sc = (lam_5891 + (rv_sc / const.c) * lam_5891).value
        lam_5891_star = (lam_5891 + (rv_star / const.c) * lam_5891).value

        # Compute y-limits
        Ca_flux = unumpy.nominal_values(best_boss)[(boss_wave >= 3900) & (boss_wave <= 4000)]
        Ca_min, Ca_max = np.min(Ca_flux), np.max(Ca_flux)
        Ca_ylim = [Ca_min - 0.1*(Ca_max-Ca_min), Ca_max + 0.1*(Ca_max-Ca_min)]

        Na_flux = unumpy.nominal_values(best_boss)[(boss_wave >= 5880) & (boss_wave <= 5910)]
        Na_min, Na_max = np.min(Na_flux), np.max(Na_flux)
        Na_ylim = [Na_min - 0.1*(Na_max-Na_min), Na_max + 0.1*(Na_max-Na_min)]

        # --- Figure layout ---
        fig = plt.figure(figsize=(18, 8))  # slightly wider figure
        gs = fig.add_gridspec(
            2, 2,
            width_ratios=[1, 2.5],   # wider right-hand subplot
            height_ratios=[1, 1],
            wspace=0.30,
            hspace=0.40              # more vertical separation
        )

        ax_na = fig.add_subplot(gs[0, 0])
        ax_ca = fig.add_subplot(gs[1, 0])
        ax_full = fig.add_subplot(gs[:, 1])  # spans both rows

        # --- Na I ---
        ax_na.plot(boss_wave, unumpy.nominal_values(best_boss), color='blue', label='BOSS')
        ax_na.plot(boss_wave, unumpy.nominal_values(scaled_best_mastars_redd), color='orange', label='MaStar')
        ax_na.axvline(5885, ls='--', color='black')
        ax_na.axvline(5905, ls='--', color='black')
        ax_na.set_ylim(Na_ylim)
        ax_na.set_xlim(5870, 5920)
        ax_na.set_title('Na I D', fontsize=18)

        # --- Ca II ---
        ax_ca.plot(boss_wave, unumpy.nominal_values(best_boss), color='blue', label='BOSS')
        ax_ca.plot(boss_wave, unumpy.nominal_values(scaled_best_mastars_redd), color='orange', label='MaStar')
        ax_ca.axvline(3915, ls='--', color='black')
        ax_ca.axvline(3955, ls='--', color='black')
        ax_ca.set_ylim(Ca_ylim)
        ax_ca.set_xlim(3870, 4000)
        ax_ca.set_title('Ca II K', fontsize=18)

        # --- Full spectrum ---
        ax_full.plot(boss_wave[100:], unumpy.nominal_values(best_boss)[100:], color='blue', label='BOSS')
        ax_full.plot(boss_wave[100:], unumpy.nominal_values(scaled_best_mastars_redd)[100:], color='orange', label='MaStar (scaled)')
        ax_full.legend(loc='best', fontsize=11)


        # Labels and title
        fig.supxlabel('Wavelength (Å)', fontsize=21, x=0.495, y=-0.01)
        fig.supylabel('Flux (10$^{-17}$ erg/s/cm$^{2}$/Å)', fontsize=21, x=0.04)

        fig.suptitle(
            rf'SDSS ID: {boss_sources[boss_index]["SDSS_ID"]} '
            rf'| ψ: {best_mastars_phi:.2f} '
            rf'| $\chi^2_{{\nu}}$: {best_red_chi2:.2f}',
            fontsize=20
        )

        specfile = boss_sources[boss_index]['SPEC_FILE'].split('.')[0]

        if savefig==True:
            print(f'fitted_images/spectrum.pdf')
            plt.savefig(f'fitted_images/{specfile}.pdf', bbox_inches='tight', facecolor='white')
            plt.close(fig)
        else:
            plt.show()


    normalized_boss = best_boss/continuum_boss
    normalized_mastars = scaled_best_mastars_redd/continuum_mastars
    
    return best_av_with_unc, best_mastars_index, best_red_chi2, best_mastars_phi, normalized_boss,normalized_mastars 


def calc_EW(boss_wave,norm_flux,line):
    '''
    line can be CaII K or NaID
    '''
    flux = unumpy.nominal_values(norm_flux)
    sig = unumpy.std_devs(norm_flux)
    
    if line=='NaI D':
        sr = SpectralRegion(5885 * u.AA, 5905 * u.AA)
    if line=='CaII K':
        sr = SpectralRegion(3915 * u.AA, 3955 * u.AA)
        
    if line=='CaII H':
        sr = SpectralRegion(3955 * u.AA, 3990 * u.AA)

    spec_w = np.array(boss_wave) * u.AA
    spec_flux = flux * (u.erg / u.s / u.AA / u.cm**2)
    uncertainty = StdDevUncertainty(sig)
    spectrum = Spectrum1D(spectral_axis=spec_w, flux=spec_flux, uncertainty=uncertainty)

    sub_spectrum = extract_region(spectrum, sr)
    ew = equivalent_width(sub_spectrum)

    sigma_ew = (np.sqrt(np.sum((sub_spectrum.uncertainty.array * sub_spectrum.flux.unit)**2)) * 
                   np.abs(sub_spectrum.spectral_axis[1] - sub_spectrum.spectral_axis[0])).value * u.Angstrom
    ew_value = ufloat(ew.value, sigma_ew.value)
    
    return ew_value
    
def get_EW(boss_norm_flux,mastars_norm_flux,boss_wave):

    boss_ew_na = calc_EW(boss_wave,boss_norm_flux,'NaI D')
    mastars_ew_na = calc_EW(boss_wave,mastars_norm_flux,'NaI D')
    
    boss_ew_caK = calc_EW(boss_wave,boss_norm_flux,'CaII K')
    mastars_ew_caK = calc_EW(boss_wave,mastars_norm_flux,'CaII K')
    
    boss_ew_caH = calc_EW(boss_wave,boss_norm_flux,'CaII H')
    mastars_ew_caH = calc_EW(boss_wave,mastars_norm_flux,'CaII H')
    
    return boss_ew_na-mastars_ew_na,boss_ew_caK-mastars_ew_caK,boss_ew_caH-mastars_ew_caH


def continuum_fit(wavelength, flux, exclude_ranges, poly_order=3, filter_size=100, final_smooth=51):
    """
    Robustly estimates the continuum by combining a strong median filter,
    polynomial fitting, and final heavy Savitzky-Golay smoothing.

    Parameters:
    wavelength : array
        The wavelength array.
    flux : array
        The flux array.
    exclude_ranges : list of tuples
        Ranges of absorption features to exclude [(start1, end1), (start2, end2), ...].
    poly_order : int
        Order of the polynomial fit for trend removal.
    filter_size : int
        Window size for the median filter.
    final_smooth : int
        Window size for the final Savitzky-Golay smoothing.

    Returns:
    continuum : array
        The estimated continuum.
    """

    # Step 1: Apply a median filter to remove sharp absorption features
    rough_continuum = median_filter(flux, size=filter_size)

    # Step 2: Fit a low-degree polynomial to remove large-scale structure
    mask = np.ones_like(wavelength, dtype=bool)
    for start, end in exclude_ranges:
        mask &= ~((wavelength >= start) & (wavelength <= end))

    poly_coeffs = np.polyfit(wavelength[mask], rough_continuum[mask], poly_order)
    poly_continuum = np.polyval(poly_coeffs, wavelength)

    # Step 3: Apply a final strong Savitzky-Golay smoothing filter
    smoothed_continuum = savgol_filter(poly_continuum, window_length=final_smooth, polyorder=5)

    return smoothed_continuum

def rebin_data(wave, flux, sig, factor):
    n = len(wave)
    n_new = n // factor
    
    # Trim the arrays so their length is divisible by the factor
    wave_trim = wave[:n_new * factor]
    flux_trim = flux[:n_new * factor]
    sig_trim = sig[:n_new * factor]
    
    # Reshape and average wavelength and flux
    wave_rebin = wave_trim.reshape(n_new, factor).mean(axis=1)
    flux_rebin = flux_trim.reshape(n_new, factor).mean(axis=1)
    
    # Properly propagate the uncertainties:
    sig_rebin = np.sqrt((sig_trim.reshape(n_new, factor) ** 2).sum(axis=1)) / factor
    
    return wave_rebin, flux_rebin, sig_rebin


def get_centroid(boss_wave,boss_flux,best_mastars_flux):

    residual = unumpy.nominal_values(boss_flux - best_mastars_flux)
    residual_err = unumpy.std_devs(boss_flux - best_mastars_flux)

    depth = -residual

    lam1, lam2 = 5891.583264, 5897.558147 
    f1, f2 = 0.641, 0.320
    lam0 = (f1*lam1 + f2*lam2) / (f1+f2)

    c_kms = 299792.458                
    vel   = c_kms*(boss_wave/lam0 - 1)

    mask = (boss_wave > 5885) & (boss_wave < 5905)
    v_mask    = vel[mask]
    depth_mask= depth[mask]
    err_mask  = residual_err[mask]

    dv = np.median(np.diff(v_mask))

    num = np.sum(depth_mask * v_mask * dv)
    den = np.sum(depth_mask * dv)
    v_cent = num/den

    sigma_v = np.sqrt(np.sum((err_mask * v_mask * dv)**2)) / den

    return v_cent,sigma_v



def process_chunk(start, end):
    write_name = f'output/fitted_NaI_{start}_{end}.fits'
    table = Table.read(read_name,memmap=True)[start:end]
    boss_sources = get_gaia(table,'GAIA_ID')
    
    boss_image = Table.read(glob.glob('../../boss_spectra/*')[0], hdu=1, unit_parse_strict='silent')
    boss_wave = (10 ** boss_image['LOGLAM']).astype(float)[300:-300]
    boss_flux = boss_image['FLUX'][300:-300]
    boss_sig = 1/np.sqrt(boss_image['IVAR'][300:-300])
    boss_wave,boss_flux,boss_sig = rebin_data(boss_wave, boss_flux, boss_sig, 1)
    
    mastars_flux_array = interpolate_mastar_flux(boss_wave)[0]
    mastars_sig_array = interpolate_mastar_flux(boss_wave)[1]
    

    n_sources = len(boss_sources)

    av_array = np.full(n_sources, np.nan)
    av_array_sig = np.full(n_sources, np.nan)
    best_red_chi2_array = np.full(n_sources, np.nan)
    best_mastars_indices = np.full(n_sources, np.nan)
    best_mastars_phis = np.full(n_sources,np.nan)
    Na_EW_array = np.full(n_sources, np.nan)
    Na_EW_sig_array = np.full(n_sources, np.nan)
    CaK_EW_array = np.full(n_sources, np.nan)
    CaK_EW_sig_array = np.full(n_sources, np.nan)
    CaH_EW_array = np.full(n_sources, np.nan)
    CaH_EW_sig_array = np.full(n_sources, np.nan)
    vel_array = np.full(n_sources,np.nan)
    vel_sig_array = np.full(n_sources,np.nan)
    
    for i in tqdm(range(n_sources), desc=f"Processing chunk {start}-{end}"):

        best_av, best_mastars_index, best_red_chi2,best_mastars_phi, boss_flux,best_mastars_flux = best_fit(boss_sources, i,boss_wave,
                                                                         mastars_flux_array,mastars_sig_array,plot=False)
        


        if best_av is not None:
            

            av_array[i] = best_av.nominal_value
            av_array_sig[i] = best_av.std_dev
            best_red_chi2_array[i] = best_red_chi2
            best_mastars_indices[i] = best_mastars_index
            best_mastars_phis[i] = best_mastars_phi

            ew_na,ew_caK,ew_caH = get_EW(boss_flux,best_mastars_flux,boss_wave)
            Na,Na_sig,CaK,CaK_sig = ew_na.nominal_value,ew_na.std_dev,ew_caK.nominal_value,ew_caK.std_dev
            CaH,CaH_sig = ew_caH.nominal_value,ew_caH.std_dev

            Na_EW_array[i] = Na
            Na_EW_sig_array[i] = Na_sig
            CaK_EW_array[i] = CaK
            CaK_EW_sig_array[i] = CaK_sig
            CaH_EW_array[i] = CaH
            CaH_EW_sig_array[i] = CaH_sig
            
            vel_value,vel_sig = get_centroid(boss_wave,boss_flux,best_mastars_flux)
            vel_array[i] = vel_value
            vel_sig_array[i] = vel_sig

        if (i + 1) % 100 == 0:
            print(f"Saving intermediate results at iteration {i + 1}")
            boss_sources['Best_Av'] = av_array
            boss_sources['Best_Av_sig'] = av_array_sig
            boss_sources['Best_redchi2'] = best_red_chi2_array
            boss_sources['Best_MASTARS_index'] = best_mastars_indices
            boss_sources['Best_phi'] = best_mastars_phis
            boss_sources['Na_EW'] = Na_EW_array
            boss_sources['Na_EW_sig'] = Na_EW_sig_array
            boss_sources['CaK_EW'] = CaK_EW_array
            boss_sources['CaK_EW_sig'] = CaK_EW_sig_array
            boss_sources['CaH_EW'] = CaH_EW_array
            boss_sources['CaH_EW_sig'] = CaH_EW_sig_array
            boss_sources['Vel'] = vel_array
            boss_sources['Vel_sig'] = vel_sig_array


            boss_sources.write(f'{write_name}', overwrite=True)

    boss_sources['Best_Av'] = av_array
    boss_sources['Best_Av_sig'] = av_array_sig
    boss_sources['Best_redchi2'] = best_red_chi2_array
    boss_sources['Best_MASTARS_index'] = best_mastars_indices
    boss_sources['Best_MASTARS_phi'] = best_mastars_phis
    boss_sources['Na_EW'] = Na_EW_array
    boss_sources['Na_EW_sig'] = Na_EW_sig_array
    boss_sources['CaK_EW'] = CaK_EW_array
    boss_sources['CaK_EW_sig'] = CaK_EW_sig_array
    boss_sources['CaH_EW'] = CaH_EW_array
    boss_sources['CaH_EW_sig'] = CaH_EW_sig_array
    boss_sources['Vel'] = vel_array
    boss_sources['Vel_sig'] = vel_sig_array

    boss_sources.write(f'{write_name}', overwrite=True)


    return 

import time
if __name__ == "__main__":
    start_time = time.time()
    start = int(sys.argv[1])
    end = int(sys.argv[2])
    process_chunk(start, end)
      
    end_time = time.time()  
    total_time = end_time - start_time 
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    
    print(f"DONE")
    print(f"Total runtime: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    

    