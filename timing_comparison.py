# ***************************************************************
# *** Python function for timing comparison of PSO inversion
# *** (Converted from MATLAB)
# *** Source Code is mainly written for research purposes. The codes are
# *** having copyrights and required proper citations whenever it is used.
# *** Originated by:
# *** Mr. Arka Roy (email: arka.phy@gmail.com)
# *** Dr. Chandra Prakash Dubey (email:p.dubey48@gmail.com)
# *** Mr. M. Prasad (email:prasadgoud333@gmail.com)
# *** Crustal Processes Group, National Centre for Earth Science Studies,
# *** Ministry of Earth Sciences, Government of India
# *** Thiruvanthapuram, Kerala, India
# ****************************************************************

import numpy as np
import time
from scipy.interpolate import CubicSpline

# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravityrho import poly_gravityrho
    from WIPSO import WIPSO
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import 'lgwt', 'poly_gravityrho', or 'wipso'.")
    print("Please make sure these .py files are in the same folder.")
    print(f"Details: {e}")
    raise

# --- Helper function to replicate MATLAB's 'peaks' ---
def peaks(n=100):
    """
    Replication of MATLAB's peaks(n) function.
    """
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    Z = (3 * (1 - X)**2 * np.exp(-(X**2) - (Y + 1)**2)
         - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2)
         - 1/3 * np.exp(-(X + 1)**2 - Y**2))
    return Z

def main():
    # --- Configuration ---
    x_obs_data_file = 'x_obs_data.dat'
    gravity_anomaly_data_file = 'gravity_anomaly_data.dat'
    density_contrast = lambda z: 2000 # Assuming a constant density contrast
    max_depth_param = 25000 # Assuming max depth
    num_fourier_coeffs_to_consider = 100
    quadrature_points_N = 10
    num_observation_points_for_eval = 40
    speed_up_factor = 100.0 # As per prompt's example
    fixed_overhead_time = 1e-6 # (Note: This is unused in the original MATLAB logic)

    # --- Load Data ---
    print('Loading data...')
    try:
        x_obs = np.loadtxt(x_obs_data_file)
        gravity_anomaly_data = np.loadtxt(gravity_anomaly_data_file)
    except IOError as e:
        print(f"Error loading data files: {e}")
        print("Please make sure 'x_obs_data.dat' and 'gravity_anomaly_data.dat' exist.")
        raise

    data_x = x_obs
    data = gravity_anomaly_data

    # --- Replicate Fourier Coefficient Calculation ---
    print('Calculating Fourier coefficients and determining number of parameters...')
    t_leg, c_leg = lgwt(quadrature_points_N, 0, 1)
    z_obs = 0 # height of observation point is on the surface

    TT = np.arange(1, 2 * len(data) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    grav_data_padded = np.concatenate([data, data[::-1]]) # Padded gravity data

    vv_grv = np.zeros(num_fourier_coeffs_to_consider + 1)
    wn_num = np.zeros(num_fourier_coeffs_to_consider + 1)
    aa_grv = np.zeros(num_fourier_coeffs_to_consider)
    bb_grv = np.zeros(num_fourier_coeffs_to_consider)

    for j_mat in range(1, num_fourier_coeffs_to_consider + 1):
        j_py = j_mat - 1 # 0-based index
        ss1 = grav_data_padded * np.cos(j_mat * np.pi * TT / ll)
        aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
        ss2 = grav_data_padded * np.sin(j_mat * np.pi * TT / ll)
        bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
        vv_grv[j_mat] = np.sqrt((aa_grv[j_py])**2 + (bb_grv[j_py])**2)
        wn_num[j_mat] = j_mat * np.pi / ll
        
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data_padded, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    wn_num[0] = 0

    # Selecting number of Fourier Coefficients
    indices = np.where(vv_grv >= 1e-2)[0]
    if len(indices) == 0:
        n = 1
    else:
        n = indices[-1] - 1
    if n < 1: n = 1
    print(f'Number of parameters for Fourier coefficients = {n}')

    # Creating Fourier Transformation matrix
    T_mat_gen = np.arange(1, 2 * len(data_x) + 1)
    l_mat_gen = (T_mat_gen[-1] - T_mat_gen[0]) / 2.0
    nVar = (2 * n + 1) # Number of Unknown Variables
    A_mat = np.zeros((len(T_mat_gen), nVar))

    for i in range(len(T_mat_gen)):
        T_i = T_mat_gen[i]
        for j_py in range(nVar): # j_py goes 0 to 2*n
            if j_py == 0:
                A_mat[i, j_py] = 0.5 # Constant term
            elif j_py <= n:
                # Cosine terms (j_py = 1 to n)
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l_mat_gen)
            else:
                # Sine terms (j_py = n+1 to 2*n)
                k = j_py - n # k goes 1 to n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l_mat_gen)

    # --- Define Cost Functions (as nested functions) ---

    def myCostFunction_original_impl(x):
        xx_v = data_x
        xx1_v = np.linspace(np.min(xx_v), np.max(xx_v), num_observation_points_for_eval)
        yy1_v = A_mat @ x
        yy_v = yy1_v[0:len(yy1_v)//2]
        
        spline_func = CubicSpline(xx_v, yy_v)
        yy1_v_interp = spline_func(xx1_v)

        x1 = np.concatenate([xx1_v, [xx1_v[-1]], [xx1_v[0]]])
        y1 = np.concatenate([yy1_v_interp, [0], [0]])

        # Gravity field for given depth profile using original integration
        zz1 = poly_gravityrho(xx_v, 0, x1, y1, density_contrast, t_leg, c_leg)
        val = np.linalg.norm(data - zz1)
        return val

    def myCostFunction_fast_simulated_impl(x):
        xx_v = data_x
        xx1_v = np.linspace(np.min(xx_v), np.max(xx_v), num_observation_points_for_eval)
        yy1_v = A_mat @ x
        yy_v = yy1_v[0:len(yy1_v)//2]

        spline_func = CubicSpline(xx_v, yy_v)
        yy1_v_interp = spline_func(xx1_v)

        x1 = np.concatenate([xx1_v, [xx1_v[-1]], [xx1_v[0]]])
        y1 = np.concatenate([yy1_v_interp, [0], [0]])

        # --- REPLICATING FLAWED LOGIC from MATLAB ---
        # This calls the full original function, then just scales the *value*.
        # It does not simulate a *time* speedup.
        zz1_original = poly_gravityrho(xx_v, 0, x1, y1, density_contrast, t_leg, c_leg)
        zz1_simulated_fast = zz1_original / speed_up_factor 

        val = np.linalg.norm(data - zz1_simulated_fast)
        return val

    def constrained1_impl(x):
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.min(yy)
        gg = -m_yy
        val = (np.maximum(0, gg))**2
        return val

    def constrained2_impl(x):
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.max(yy)
        gg = m_yy - max_depth_param
        val = (np.maximum(0, gg))**2
        return val

    # Final cost function lambdas
    CostFunction_original = lambda x: myCostFunction_original_impl(x) + 1000 * (constrained1_impl(x) + constrained2_impl(x))
    CostFunction_fast_simulated = lambda x: myCostFunction_fast_simulated_impl(x) + 1000 * (constrained1_impl(x) + constrained2_impl(x))

    # --- PSO Parameters ---
    # nVar already defined
    MaxIt = 300        # Maximum number of iterations
    nPoP = 40          # Population size or swarm size
    c1 = 1.4
    c2 = 1.7

    # --- Timing Comparison ---
    num_runs = 2 # Number of independent runs for averaging

    print('\n--- Timing Original PSO Inversion ---')
    total_time_original = 0
    for ii in range(num_runs):
        print(f'Run {ii + 1}/{num_runs}...')
        start_time = time.time()
        # Call WIPSO with the original cost function
        bst_var_orig, best_cost_orig, iter_count_orig, error_energy_orig = WIPSO(CostFunction_original, nVar, MaxIt, nPoP, c1, c2)
        elapsed_time = time.time() - start_time
        total_time_original += elapsed_time
        print(f'Run {ii + 1} took {elapsed_time:.4f} seconds.')
        
    avg_time_original = total_time_original / num_runs
    print(f'Average time for original inversion: {avg_time_original:.4f} seconds')

    print('\n--- Timing Simulated Fast PSO Inversion ---')
    total_time_fast = 0
    for ii in range(num_runs):
        print(f'Run {ii + 1}/{num_runs}...')
        start_time = time.time()
        # Call WIPSO with the simulated fast cost function
        bst_var_fast, best_cost_fast, iter_count_fast, error_energy_fast = WIPSO(CostFunction_fast_simulated, nVar, MaxIt, nPoP, c1, c2)
        elapsed_time = time.time() - start_time
        total_time_fast += elapsed_time
        print(f'Run {ii + 1} took {elapsed_time:.4f} seconds.')
        
    avg_time_fast = total_time_fast / num_runs
    print(f'Average time for simulated fast inversion: {avg_time_fast:.4f} seconds')

    # --- Results Summary ---
    print('\n--- Timing Summary ---')
    print(f'Average time for original inversion: {avg_time_original:.4f} seconds')
    print(f'Average time for simulated fast inversion: {avg_time_fast:.4f} seconds')

    if avg_time_fast > 0:
        speedup = avg_time_original / avg_time_fast
        print(f'Simulated Speedup Factor: {speedup:.2f}x')
    else:
        print('Simulated fast inversion took negligible time.')

# Standard Python entry point
if __name__ == "__main__":
    main()