# ***************************************************************
# *** Python function for inversion of sedimentary basin from observed
#     gravity anomalies.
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

##Python function for inversion of sedimentary basin using PSO and adaptive
##Fourier coefficients

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# --- Import custom functions ---
# These files (wipso.py, poly_gravityrho.py, lgwt.py) 
# must be in the same folder.
try:
    from WIPSO import WIPSO
    from poly_gravityrho import poly_gravityrho
    from lgwt import lgwt  # <-- **** CORRECTED IMPORT ****
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import 'WIPSO', 'poly_gravityrho', or 'lgwt'.")
    print("Please make sure 'wipso.py', 'poly_gravityrho.py', and 'lgwt.py' "
          "are in the same folder.")
    print(f"Details: {e}")
    raise


def Fourier_PSO(x_obs_data, gravity_anomaly_data, density, max_depth):
    
    #input:
    #    1. x_obs_data      =  data file for horizontal location of
    #                          observation points (single column data file in ascii format in m.)
    #    2. gravity_anomaly_data =  corresponding gravity anomaly data file at the
    #                          observation points (single column data file in ascii format in mGal)
    #    3. density         =  density contrast as a function of z in
    #                          kg/m^3 (passed as a Python function)
    #    4. max_depth       =  Maximum depth bound for inversion
    
    #output:
    #   1.depth_inverted    = inverted depth profile of sedimentary basin
    #                         at the locations of horizontal observation
    #                         points in m.
    #   2.grav_inverted    =  inverted gravity anomaly of sedimentary basin
    #                         at the locations of horizontal observation
    #                         points in mGal.

    ## Gravity anomaly and its inversion for any sedimentary basin
    
    #import data for observation points and gravity anomaly
    try:
        x_obs = np.loadtxt(x_obs_data)
        zz1 = np.loadtxt(gravity_anomaly_data)
    except IOError as e:
        print(f"Error loading data files: {e}")
        print("Please make sure data files exist and filenames are correct.")
        raise
        
    # t and c are Legendre Gaussian quadrature points for numerical integration
    # [t_leg,c_leg]=lgwt(10,0,1);
    # --- **** THIS IS THE CORRECTED SECTION **** ---
    t_leg, c_leg = lgwt(10, 0, 1)
    
    z_obs=0   #height of observation point is in surface

    #Fourier coefficients for Gravity anomaly
    TT = np.arange(1, 2 * len(zz1) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    
    # grav_data=[zz1 fliplr(zz1)];
    grav_data = np.concatenate([zz1, zz1[::-1]])

    # 1st 100 Fourier Coefficients 
    n_coeffs = 100
    aa_grv = np.zeros(n_coeffs)
    bb_grv = np.zeros(n_coeffs)
    vv_grv = np.zeros(n_coeffs + 1) # Size n+1 to match MATLAB 1-based index
    wn_num = np.zeros(n_coeffs + 1)
    
    for j_mat in range(1, n_coeffs + 1): # j_mat goes from 1 to 100
        j_py = j_mat - 1 # Corresponding 0-based index (0 to 99)
        
        ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)
        aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
        
        ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
        
        vv_grv[j_mat] = np.sqrt((aa_grv[j_py])**2 + (bb_grv[j_py])**2)
        wn_num[j_mat] = j_mat * np.pi / ll
        
    #normalization of Fourier Coefficients of Gravity anomaly 
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    
    wn_num[0] = 0
    
    plt.figure(1)
    plt.semilogy(wn_num[0:51], vv_grv[0:51])
    plt.semilogy(wn_num[0:51], 1e-2 * np.ones(51), 'k--')
    plt.title('Fourier power spectrum for gravity anomaly')
    plt.xlabel('Wavenumbers')
    plt.ylabel('Amplitude')

    #selecting number of Fourier Coefficients    
    indices = np.where(vv_grv >= 1e-2)[0]
    # Check if any index was found
    if len(indices) == 0:
        print("Warning: No Fourier coefficients found above threshold 1e-2.")
        n = 1 # Default to a small number
    else:
        n = indices[-1] - 1 # Get last index and subtract 1
    
    # Ensure n is at least 1
    if n < 1: n = 1
    
    print(f'Number of parameters for Fourier coefficients of Depth profile = {n}')
    data_x = x_obs #data for horizontal locations
    data = zz1     #data for gravity anomaly  

    ## creating Fourier Transformation matrix for multiplication 
    T = np.arange(1, 2 * len(data_x) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = (2 * n + 1) # Total number of variables
    A_mat = np.zeros((len(T), nVar))
    
    for i in range(len(T)):
        T_i = T[i]
        for j in range(nVar): # j goes from 0 to 2*n
            if j == 0:
                A_mat[i, j] = 0.5 # Constant term (j=0)
            elif j <= n:
                # Cosine terms (j=1 to n)
                A_mat[i, j] = np.cos(j * np.pi * T_i / l)
            else:
                # Sine terms (j=n+1 to 2*n)
                k = j - n # k goes from 1 to n
                A_mat[i, j] = np.sin(k * np.pi * T_i / l)

    ## Problem Definition
    
    # ---- Nested Helper Functions ----
    # These are defined inside Fourier_PSO to access its variables
    
    def myCostFunction(x, x_obs, data, A_mat, t_leg, c_leg, density):
        xx_v = x_obs
        xx1_v = np.linspace(np.min(xx_v), np.max(xx_v), 40)
        
        yy1_v = A_mat @ x 
        
        yy_v = yy1_v[0:len(yy1_v)//2]
        
        spline_func_v = CubicSpline(xx_v, yy_v)
        yy1_v_interp = spline_func_v(xx1_v)
        
        x1 = np.concatenate([xx1_v, [xx1_v[-1]], [xx1_v[0]]])
        y1 = np.concatenate([yy1_v_interp, [0], [0]])
        
        zz1 = poly_gravityrho(xx_v, 0, x1, y1, density, t_leg, c_leg)
        
        val = np.linalg.norm(data - zz1)
        return val

    def constrained1(x, A_mat):
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.min(yy)
         gg = -m_yy 
         val = (np.maximum(0, gg))**2
         return val

    def constrained2(x, A_mat, max_depth):
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.max(yy)
         gg = m_yy - max_depth
         val = (np.maximum(0, gg))**2
         return val

    # ---- End of Nested Functions ----

    ####    Optimization of Sayula using PSO     %%%%
    c1=1.4; c2=1.7; 
    
    CostFunction = lambda x: (myCostFunction(x, x_obs, data, A_mat, t_leg, c_leg, density)
                            + 1000 * (constrained1(x, A_mat) + 
                                      constrained2(x, A_mat, max_depth)))
                                      
    MaxIt = 10          #Maximum number of iterations
    nPoP =  40            #Population size or swarm size
    
    n_runs = 1
    all_best = np.zeros(n_runs)
    all_var = np.zeros((nVar, n_runs))
    err_enrgy = np.zeros((MaxIt, n_runs)) 
    
    for ii in range(n_runs):
        print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
        bst_var, best_cost, iter_count, error_energy, all_var, all_cost = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
        
        all_best[ii] = best_cost
        all_var[:, ii] = bst_var 
        
        # Handle cases where iter_count < MaxIt
        run_len = len(error_energy)
        err_enrgy[0:run_len, ii] = error_energy
        # Pad the rest with the final value if it stopped early
        err_enrgy[run_len:, ii] = error_energy[-1]

    #finding best model 
    val = np.min(all_best)
    id = np.argmin(all_best) # 0-based index
    
    print(f"\n--- Best model found in run {id + 1} with cost: {val} ---")
    
    best_var = all_var[:, id] 
    best_error = err_enrgy[:, id] 
                
    ## Plotting    
    ####    Plotting the results for Optimization model    %%%%
    x = best_var 
    xx = x_obs    
         
    xx1 = np.linspace(np.min(xx), np.max(xx), 40)
    
    yy_eval = A_mat @ x 
    
    yy = yy_eval[0:len(yy_eval)//2]
    
    spline_func = CubicSpline(xx, yy)
    yy1 = spline_func(xx1)
    
    x1 = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
    y1 = np.concatenate([yy1, [0], [0]])
    
    zz_eval = poly_gravityrho(xx, 0, x1, y1, density, t_leg, c_leg)
    depth_inverted = yy
    grav_inverted = zz_eval
    
    #true model 
    plt.figure(2)
    
    # --- Bottom Subplot (Depth Profile) ---
    ax_depth = plt.subplot(2, 1, 2)
    
    xx_p = np.concatenate([[xx1[0]], xx1, [xx1[-1]]])
    depth_p = np.concatenate([[0], yy1, [0]])
    
    zd_p = density(depth_p)
    
    # Use fill for the patch
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='Inverted Model')
    plt.set_cmap('copper')
    
    #optimized model 
    ax_depth.plot(xx1, yy1, linewidth=1.25, color='r')
    
    ax_depth.invert_yaxis()
    
    # Create a mappable object for the colorbar
    norm_c = plt.Normalize(vmin=np.min(zd_p), vmax=np.max(zd_p))
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([]) # Dummy array
    
    c = plt.colorbar(sm, ax=ax_depth, location='bottom')
    c.set_label('Density contrast (kg/m^3)')
    
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.set_title('Depth profile')
    ax_depth.grid(True)

    # --- Top Subplot (Gravity Anomaly) ---
    ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    
    ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
    ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title('Gravity anomaly ')
    ax_grav.legend(loc='lower right')
    ax_grav.grid(True)
    # Hide x-axis labels on the top plot
    plt.setp(ax_grav.get_xticklabels(), visible=False)

    
    # Adjust layout
    plt.tight_layout()

    #RMSE for gravity  
    N_g = len(data) #Number of Observation points 
    rmse_raw = np.sqrt(np.sum((data - zz_eval)**2) / N_g)
    RMSE_g = rmse_raw / (np.max(data) - np.min(data))

    print(f'Normalized RMSE in gravity field = {RMSE_g}')
         
    return depth_inverted, grav_inverted

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%