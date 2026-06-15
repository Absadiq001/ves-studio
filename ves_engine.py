import numpy as np
import scipy.special as sp
from scipy.integrate import quad
from scipy.optimize import least_squares

def resistivity_transform(lambd, thicknesses, resistivities):
    """
    Computes the 1D layered earth resistivity transform T(lambda)
    using Koefoed's recurrence relation.
    """
    n = len(resistivities)
    T = resistivities[-1]
    
    for i in range(n - 2, -1, -1):
        rho = resistivities[i]
        h = thicknesses[i]
        tanh_lh = np.tanh(lambd * h)
        T = (T + rho * tanh_lh) / (1.0 + T * tanh_lh / rho)
        
    return T

def apparent_resistivity_schlumberger_single(s, thicknesses, resistivities):
    """
    Computes apparent resistivity for a single s = AB/2 spacing.
    Uses adaptive numerical integration over intervals of size pi.
    """
    rho1 = resistivities[0]
    step = np.pi
    total_integral = 0.0
    
    for i in range(80):
        u1 = i * step
        u2 = (i + 1) * step
        integrand = lambda u: (resistivity_transform(u / s, thicknesses, resistivities) - rho1) * sp.j1(u) * u
        val, _ = quad(integrand, u1, u2, limit=100, epsabs=1e-10, epsrel=1e-6)
        total_integral += val
        
        if i > 5 and abs(val) < 1e-8:
            break
            
    return rho1 + total_integral

def apparent_resistivity_schlumberger(s_array, thicknesses, resistivities):
    """
    Computes apparent resistivity for an array of AB/2 values.
    """
    s_array = np.atleast_1d(s_array)
    return np.array([apparent_resistivity_schlumberger_single(s, thicknesses, resistivities) for s in s_array])

def apparent_resistivity_wenner_single(a, thicknesses, resistivities):
    """
    Computes apparent resistivity for a single Wenner spacing a.
    Uses adaptive numerical integration over intervals of size pi.
    """
    rho1 = resistivities[0]
    step = np.pi
    total_integral = 0.0
    
    for i in range(80):
        u1 = i * step
        u2 = (i + 1) * step
        integrand = lambda u: 2.0 * (resistivity_transform(u / a, thicknesses, resistivities) - rho1) * (sp.j0(u) - sp.j0(2.0 * u))
        val, _ = quad(integrand, u1, u2, limit=100, epsabs=1e-10, epsrel=1e-6)
        total_integral += val
        
        if i > 5 and abs(val) < 1e-8:
            break
            
    return rho1 + total_integral

def apparent_resistivity_wenner(a_array, thicknesses, resistivities):
    """
    Computes apparent resistivity for an array of Wenner spacings.
    """
    a_array = np.atleast_1d(a_array)
    return np.array([apparent_resistivity_wenner_single(a, thicknesses, resistivities) for a in a_array])

def get_rms_error(rho_obs, rho_calc):
    """
    Computes the relative Root-Mean-Square (RMS) error in percent.
    """
    return np.sqrt(np.mean(((rho_obs - rho_calc) / rho_obs) ** 2)) * 100.0

def invert_ves(spacings, rho_obs, num_layers, initial_thicknesses, initial_resistivities, array_type='Schlumberger'):
    """
    Performs 1D VES inversion using non-linear least squares in log-space.
    """
    n_thick = num_layers - 1
    x0 = np.hstack((initial_thicknesses, initial_resistivities))
    y0 = np.log(x0)
    
    def residuals(y):
        x = np.exp(y)
        h = x[:n_thick]
        rho = x[n_thick:]
        
        if array_type.lower() == 'schlumberger':
            rho_calc = apparent_resistivity_schlumberger(spacings, h, rho)
        else:
            rho_calc = apparent_resistivity_wenner(spacings, h, rho)
            
        return (rho_obs - rho_calc) / rho_obs
        
    res = least_squares(residuals, y0, method='lm')
    
    x_opt = np.exp(res.x)
    h_opt = x_opt[:n_thick]
    rho_opt = x_opt[n_thick:]
    
    if array_type.lower() == 'schlumberger':
        rho_calc = apparent_resistivity_schlumberger(spacings, h_opt, rho_opt)
    else:
        rho_calc = apparent_resistivity_wenner(spacings, h_opt, rho_opt)
        
    rms = get_rms_error(rho_obs, rho_calc)
    
    return {
        'thicknesses': h_opt.tolist(),
        'resistivities': rho_opt.tolist(),
        'calculated_rho': rho_calc.tolist(),
        'rms': rms,
        'success': res.success,
        'message': res.message,
        'nfev': res.nfev
    }

# ==============================================================================
# 2D ERT MODELING FUNCTIONS
# ==============================================================================

def compute_2d_sensitivities(electrodes, measurements, cell_x, cell_z, eps=0.25):
    """
    Precomputes the 2D ERT sensitivity matrix for a set of measurements
    over a 2D grid of cell centers, using point-source superposition.
    
    Parameters:
    -----------
    electrodes : ndarray
        1D array of electrode horizontal coordinates (length N_elec).
    measurements : list of tuples
        List of tuples: (x_A, x_B, x_M, x_N, spacing_a) or (x_A, x_B, x_M, x_N, factor_n).
    cell_x : ndarray
        1D array of horizontal cell centers.
    cell_z : ndarray
        1D array of vertical cell centers (depths).
    eps : float
        Regularization parameter to avoid division by zero near electrodes.
        
    Returns:
    --------
    sens_matrix : ndarray
        Sensitivity matrix of shape (n_measurements, len(cell_z), len(cell_x)).
        Each measurement sensitivity slice is normalized to sum to 1.0.
    """
    nz = len(cell_z)
    nx = len(cell_x)
    n_meas = len(measurements)
    
    sens_matrix = np.zeros((n_meas, nz, nx))
    X, Z = np.meshgrid(cell_x, cell_z)
    
    def S_pole_pole(xC, xP):
        # 2D sensitivity for a pole-pole configuration in a homogeneous half-space
        rC2 = (X - xC)**2 + Z**2 + eps
        rP2 = (X - xP)**2 + Z**2 + eps
        num = (X - xC) * (X - xP) + Z**2 + eps
        den = (rC2**1.5) * (rP2**1.5)
        return (1.0 / np.pi**2) * (num / den)
        
    for idx, (xA, xB, xM, xN, _) in enumerate(measurements):
        # Superposition for a four-electrode array:
        # S = S_AM - S_AN - S_BM + S_BN
        S_AM = S_pole_pole(xA, xM)
        S_AN = S_pole_pole(xA, xN)
        S_BM = S_pole_pole(xB, xM)
        S_BN = S_pole_pole(xB, xN)
        
        S = S_AM - S_AN - S_BM + S_BN
        
        # Normalize weights so that a uniform change results in a consistent background
        sum_S = np.sum(S)
        if abs(sum_S) > 1e-10:
            sens_matrix[idx, :, :] = S / sum_S
        else:
            sens_matrix[idx, :, :] = S
            
    return sens_matrix

def forward_model_2d(rho_grid, sens_matrix, rho_bg):
    """
    Computes apparent resistivities for a 2D model grid using the Born log-sensitivity approximation.
    
    Parameters:
    -----------
    rho_grid : ndarray
        2D array of grid resistivities of shape (n_z, n_x).
    sens_matrix : ndarray
        Precomputed sensitivity matrix of shape (n_measurements, n_z, n_x).
    rho_bg : float
        Background resistivity value used as the reference state.
        
    Returns:
    --------
    rho_a : ndarray
        1D array of calculated apparent resistivities (length n_measurements).
    """
    n_meas = sens_matrix.shape[0]
    # Flatten the grid for fast matrix operations
    rho_flat = rho_grid.flatten()
    sens_flat = sens_matrix.reshape(n_meas, -1)
    
    # Born log-sensitivity formulation:
    # ln(rho_a) = ln(rho_bg) + J @ ln(rho / rho_bg)
    ln_ratio = np.log(rho_flat / rho_bg)
    ln_rho_a = np.log(rho_bg) + sens_flat @ ln_ratio
    
    return np.exp(ln_rho_a)
