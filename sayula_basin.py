# ***************************************************************
# *** Python code for Real Model of Sayula Basin, Mexico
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

#Final Model of Sayula Basin for gravity field and inversion
import numpy as np
import matplotlib.pyplot as plt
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

def main():
    plt.close('all')

    ## Gravity anomaly of Sayula Basin and depth profile
    
    #t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    #Load data
    try:
        depth = np.loadtxt('depth_sayula.dat')
        x_obs = np.loadtxt('x_obs_sayula.dat')
        zz1 = np.loadtxt('gravity_anomaly_sayula.dat')
    except IOError as e:
        print(f"Error loading data files: {e}")
        print("Please make sure the sayula .dat files exist in the same folder.")
        raise
   
    #Finding Gravity field of the basin for depth varying density
    density = lambda z: (-0.8 + 0.7147 * (z * 1e-3) - 0.229 * (z * 1e-3)**2) * 1000
    z_obs = 0   #height of observation point is in surface
    
    #Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    #Gravity anomaly for depth varying density model 
    zz2 = zz1.copy()
    
    #Fourier coefficients for Gravity anomaly
    TT = np.arange(1, 2 * len(zz1) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    
    #Gravity data for Fourier series 
    grav_data = np.concatenate([zz1, zz1[::-1]]) # fliplr(zz1)
    #Depth data for Fourier series 
    depth_data = np.concatenate([depth, depth[::-1]]) # fliplr(depth)
    
    #1st 100 Fourier Coefficients
    n_coeffs = 100
    aa_grv = np.zeros(n_coeffs)
    bb_grv = np.zeros(n_coeffs)
    vv_grv = np.zeros(n_coeffs + 1)
    aa_dep = np.zeros(n_coeffs)
    bb_dep = np.zeros(n_coeffs)
    vv_dep = np.zeros(n_coeffs + 1)
    wn_num = np.zeros(n_coeffs + 1)
    
    for j_mat in range(1, n_coeffs + 1): # j_mat from 1 to 100
        j_py = j_mat - 1 # j_py from 0 to 99
      
        #coefficients for Gravity field 
        ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT) # np.trapz(y, x)
        ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
        vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
      
        #coefficients for Depth Profile  
        dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
        # --- NOTE: Corrected potential typo from original MATLAB script ---
        # Original line 60 was: dd2=grav_data.*sin(j*pi*TT/ll);
        dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
        vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
        wn_num[j_mat] = j_mat * np.pi / ll
        
    #normalization of Fourier Coefficients of Gravity anomaly 
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    
    #normalization of Fourier Coefficients of Depth Profile 
    vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
    vv_dep = vv_dep / np.max(vv_dep)
    wn_num[0] = 0
    
    plt.figure(1)
    #Plotting the Fourier Spectrum of Gravity anomaly
    plt.subplot(2, 1, 1)
    plt.semilogy(wn_num[0:51], vv_grv[0:51])
    plt.semilogy(wn_num[0:51], 1e-2 * np.ones(51), 'k--')
    plt.title('Fourier power spectrum for gravity anomaly of Sayula basin')
    plt.xlabel('Wavenumbers')
    plt.ylabel('Amplitude')
    
    #Plotting the Fourier Spectrum of Depth profile
    plt.subplot(2, 1, 2)
    plt.semilogy(wn_num[0:51], vv_dep[0:51])
    plt.title('Fourier power spectrum for depth profile of Sayula basin (Garcıa-Abdeslem2003)')
    plt.xlabel('Wavenumbers')
    plt.ylabel('Amplitude')
    plt.tight_layout()
    
    #selecting number of Fourier Coefficients    
    indices = np.where(vv_grv >= 1e-2)[0]
    if len(indices) == 0:
        print("Warning: No Fourier coefficients found above threshold. Defaulting n=1.")
        n = 1
    else:
        n = indices[-1] - 1 # find(..., 1, 'last')-1
    if n < 1: n = 1 # Ensure n is at least 1
    
    print(f'Number of parameters for Fourier coefficients of Depth profile = {n}')
    data_x = x_obs #data for horizontal locations
    data = zz1     #data for gravity anomaly  

    ## creating Fourier Transformation matrix for multiplication 
    T = np.arange(1, 2 * len(data_x) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = (2 * n + 1)
    A_mat = np.zeros((len(T), nVar))

    for i in range(len(T)):
        T_i = T[i]
        for j_py in range(nVar): # j_py goes 0 to 2*n
            if j_py == 0:
                A_mat[i, j_py] = 0.5 # Constant term
            elif j_py <= n:
                # Cosine terms (j_py = 1 to n)
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
            else:
                # Sine terms (j_py = n+1 to 2*n)
                k = j_py - n # k goes 1 to n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)
     
    ## Problem Definition
    
    # ---- Nested Objective functions and Constraints ----
    
    def myCostFunction(x, data, A_mat, t_leg, c_leg):
         #observation points (using hardcoded values from MATLAB)
         xx = np.linspace(0, 15980.273, 101)
         #40 linearly spaced data points
         xx1 = np.linspace(np.min(xx), np.max(xx), 40)
         
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         
         spline_func = CubicSpline(xx, yy)
         yy1_interp = spline_func(xx1)
         
         #close polygonal form of depth profile 
         x1_poly = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
         y1_poly = np.concatenate([yy1_interp, [0], [0]])
         
         density_cost = lambda z: (-0.8 + 0.7147 * (z * 1e-3) - 0.229 * (z * 1e-3)**2) * 1000
         
         #gravity field for given depth profile 
         zz1_cost = poly_gravityrho(xx, 0, x1_poly, y1_poly, density_cost, t_leg, c_leg)
         
         #misfit functional
         val = np.linalg.norm(data - zz1_cost)
         return val

    def constrained1(x, A_mat):
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.min(yy)
         gg = -m_yy
         val = (np.maximum(0, gg))**2
         return val

    def constrained2(x, A_mat):
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.max(yy)
         gg = m_yy - 6000
         val = (np.maximum(0, gg))**2
         return val
    # ---- End of Nested Functions ----
    
    # %%%%    Optimization of Sayula using PSO     %%%%
    c1 = 1.4; c2 = 1.7
    
    #Cost function with constraints for optimization
    CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg)
                            + 1000 * (constrained1(x, A_mat) + 
                                      constrained2(x, A_mat)))
    
    MaxIt = 300           #Maximum number of iterations
    nPoP =  40            #Population size or swarm size
    
    #Loop for 1 independent run
    n_runs = 2
    # Pre-allocate (size 1)
    all_best = np.zeros(n_runs)
    all_var = np.zeros((nVar, n_runs))
    err_enrgy = np.zeros((MaxIt, n_runs))
    
    for ii in range(n_runs):
        print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
        #Calling the function for optimization using PSO
        # (Assuming WIPSO returns 4 items)
        bst_var, best_cost, iter_count, error_energy, all_var_history, all_cost_history = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)

        
        #Saving all best cost and parameters for each independent run 
        all_best[ii] = best_cost
        all_var[:, ii] = bst_var
        
        run_len = len(error_energy)
        err_enrgy[0:run_len, ii] = error_energy
        if run_len < MaxIt: # Pad with last value
            err_enrgy[run_len:, ii] = error_energy[-1]
            
    #finding best model 
    val = np.min(all_best)
    id = np.argmin(all_best)
    
    #Parameters for best Model 
    best_var = all_var[:, id]
    #error energy for best model 
    best_error = err_enrgy[:, id]
    
    #saving error energy data for plotting 
    np.savetxt('error_energy_sayula', best_error)
            
    ## Plotting    
    # %%%%    Plotting the results for Optimization model    %%%%
    x = best_var #Fourier coefficients for optimized model
    xx = x_obs    # observation points
    
    #gravity field at 40 discrete data points  
    xx1 = np.linspace(np.min(xx), np.max(xx), 40)
    
    #depth profile from optimized Fourier coefficients
    yy_eval = A_mat @ x
    yy = yy_eval[0:len(yy_eval)//2]
    
    spline_func = CubicSpline(xx, yy)
    yy1 = spline_func(xx1)
    
    #close polygonal form of depth profile 
    x1_poly = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
    y1_poly = np.concatenate([yy1, [0], [0]])
    
    #gravity field for optimized depth profile 
    zz_eval = poly_gravityrho(xx, 0, x1_poly, y1_poly, density, t_leg, c_leg)
    
    #true model 
    plt.figure(2)
    
    # --- Bottom Subplot (Depth Profile) ---
    ax_depth = plt.subplot(2, 1, 2)
    
    xx_p = np.concatenate([[0], xx, [xx[-1]]])
    depth_p = np.concatenate([[0], depth, [0]])
    
    #patch plot for true model 
    zd_p = density(depth_p)
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='Garcıa-Abdeslem2003')
    plt.set_cmap('copper')
    
    #optimized model 
    ax_depth.plot(xx1, yy1, linewidth=1.25, color='r', label='Best Model')
    
    ax_depth.invert_yaxis()
    
    # Create manual colorbar
    norm_c = plt.Normalize(vmin=np.min(zd_p), vmax=np.max(zd_p))
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    c = plt.colorbar(sm, ax=ax_depth, location='bottom')
    c.set_label('Density contrast (kg/m^3)')
    
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.legend(loc='lower right')
    ax_depth.set_title('Depth profile of Sayula Basin')
    ax_depth.grid(True) # box on

    # --- Top Subplot (Gravity Anomaly) ---
    ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    
    #Observed 
    ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
    #Inverted 
    ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
    #Axis lebeling 
    ax_grav.set_xlabel('Observation points(m)')
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title('Gravity anomaly of Sayula Basin ')
    ax_grav.legend(loc='lower right')
    ax_grav.grid(True) # box on
    plt.setp(ax_grav.get_xticklabels(), visible=False)
    
    plt.tight_layout()
     
    ## RMSE Estimation 
    N_g = len(data) #Number of Observation points 
    N_d = len(depth) #Number of Observation points 
    
    #RMSE of given model 
    RMSE_g = np.sqrt(np.sum((data - zz_eval)**2) / N_g) / (np.max(data) - np.min(data))
    #RMSE of True model 
    RMSE_true = np.sqrt(np.sum((data - zz2)**2) / N_g) / (np.max(data) - np.min(data))
    # RMSE error for depth profile 
    RMSE_d = np.sqrt(np.sum((depth - yy)**2) / N_d) / (np.max(depth) - np.min(depth))
    
    print(f'RMSE in gravity field={RMSE_g}, and in depth profile={RMSE_d}')
    print(f'True RMSE in gravity field={RMSE_true}')

    # Show all plots
    plt.show()

# Standard Python entry point
if __name__ == "__main__":
    main()