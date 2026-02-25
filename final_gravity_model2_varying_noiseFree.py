# ***************************************************************
# *** Python code for synthetic model-2 with varying density distribution
# *** NOISE-FREE VERSION - ALL BUGS FIXED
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


# Final synthetic 2nd model for gravity field and inversion
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, griddata
import time


# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravityrho import poly_gravityrho
    from WIPSO import WIPSO
    from pca_reduction import pca_reduction
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import a required local file.")
    print(f"Make sure lgwt.py, poly_gravityrho.py, WIPSO.py, and pca_reduction.py are in the same folder.")
    print(f"Details: {e}")
    raise


# --- Helper function to replicate MATLAB's 'peaks' ---
def peaks(n=200):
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


# --- Main Script Logic ---
def main():
    plt.close('all')


    ####    Creation of Synthetic Model and finding Gravity anomaly     ####
    
    # Function for Synthetic Example of depth of the basin
    z_peaks = peaks(200)
    # MATLAB: (51*2+1,:) -> (103, :) -> Python index 102
    # MATLAB: (9*2+1,:)  -> (19, :)  -> Python index 18
    yy = (z_peaks[102, :] * 450) + (np.abs(z_peaks[18, :]) * 450)
    
    # MATLAB: yy(74:200) -> Python index 73 to 199 (inclusive)
    y_peaks = yy[73:200]
    
    # t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    # Synthetic depth and observation points
    x_obs = np.linspace(0, 5000, len(y_peaks))
    depth = y_peaks
    
    # Finding Gravity field of the basin for varying density
    density = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000 
    z_obs = 0   # Height of observation point is at surface
    
    # Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    # Gravity anomaly for varying density model 
    zz1 = poly_gravityrho(x_obs, z_obs, xx1, yy1, density, t_leg, c_leg)
    zz2 = zz1.copy()  # Save the noise-free data
    
    # *** NOISE-FREE VERSION: No noise added ***
    # (Original noisy line commented out)
    # zz1 = zz1 + np.sqrt(0.25) * np.random.randn(*zz1.shape) + 0
    
    # Fourier coefficients for Gravity anomaly
    TT = np.arange(1, 2 * len(zz1) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    
    # Gravity data for Fourier series 
    grav_data = np.concatenate([zz1, zz1[::-1]])
    # Depth data for Fourier series 
    depth_data = np.concatenate([depth, depth[::-1]])
    
    # 1st 100 Fourier Coefficients
    n_coeffs = 100
    aa_grv = np.zeros(n_coeffs)
    bb_grv = np.zeros(n_coeffs)
    vv_grv = np.zeros(n_coeffs + 1)
    aa_dep = np.zeros(n_coeffs)
    bb_dep = np.zeros(n_coeffs)
    vv_dep = np.zeros(n_coeffs + 1)
    wn_num = np.zeros(n_coeffs + 1)
    
    for j_mat in range(1, n_coeffs + 1):
        j_py = j_mat - 1
        
        # Coefficients for Gravity field 
        ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
        ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
        vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
        
        # Coefficients for Depth Profile  
        dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
        dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
        vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
        wn_num[j_mat] = j_mat * np.pi / ll
        
    # Normalization of Fourier Coefficients of Gravity anomaly 
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    
    # Normalization of Fourier Coefficients of Depth Profile 
    vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
    vv_dep = vv_dep / np.max(vv_dep)
    wn_num[0] = 0
    
    # Plotting the Fourier Spectrum
    plt.figure(1)
    plt.subplot(2, 1, 1)
    plt.semilogy(wn_num[0:51], vv_grv[0:51])
    plt.semilogy(wn_num[0:51], 1e-2 * np.ones(51), 'k--')
    plt.title('Fourier power spectrum for gravity anomaly')
    plt.xlabel('Wavenumbers')
    plt.ylabel('Amplitude')
    
    plt.subplot(2, 1, 2)
    plt.semilogy(wn_num[0:51], vv_dep[0:51])
    plt.title('Fourier power spectrum for depth profile')
    plt.xlabel('Wavenumbers')
    plt.ylabel('Amplitude')
    plt.tight_layout()


    # Selecting number of Fourier Coefficients    
    indices = np.where(vv_grv >= 1e-2)[0]
    if len(indices) == 0:
        print("Warning: No Fourier coefficients found above threshold. Defaulting n=1.")
        n = 1
    else:
        n = max(1, indices[-1])  # Fixed: Ensure n >= 1
    
    print(f'Number of parameters for Fourier coefficients of Depth profile = {n}')
    data_x = x_obs
    data = zz1
    
    # Correlation coefficients
    cc = np.corrcoef(vv_grv, vv_dep)
    print(f'Correlation coefficients of power spectrum for gravity and depth profile is {cc[0, 1]}')


    ## Creating Fourier Transformation matrix for multiplication 
    T = np.arange(1, 2 * len(data_x) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = (2 * n + 1)
    A_mat = np.zeros((len(T), nVar))


    for i in range(len(T)):
        T_i = T[i]
        for j_py in range(nVar):
            if j_py == 0:
                A_mat[i, j_py] = 0.5
            elif j_py <= n:
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
            else:
                k = j_py - n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)
     
    ## Problem Definition
    
    # ---- Nested Objective functions and Constraints ----
    
    def myCostFunction(x, data, A_mat, t_leg, c_leg, x_obs):
        # Observation points - Fixed: use actual x_obs
        xx = x_obs
        # 40 linearly spaced data points
        xx1 = np.linspace(np.min(xx), np.max(xx), 40)
        
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        
        spline_func = CubicSpline(xx, yy)
        yy1_interp = spline_func(xx1)
        
        # Close polygonal form of depth profile 
        x1 = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
        y1 = np.concatenate([yy1_interp, [0], [0]])

        # Density contrast
        density_cost = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000 
        
        # Gravity field for given depth profile 
        zz1_cost = poly_gravityrho(xx, 0, x1, y1, density_cost, t_leg, c_leg)
        
        # Misfit functional
        val = (np.linalg.norm(data - zz1_cost) / np.linalg.norm(data)) * 100
        return val


    def constrained1(x, A_mat):
        # Depth profile
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.min(yy)
        # Penalty barrier method for minimum bound 
        gg = -m_yy
        val = (np.maximum(0, gg))**2
        return val


    def constrained2(x, A_mat):
        # Depth profile
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.max(yy)
        # Penalty barrier method for maximum bound 
        gg = m_yy - 6000
        val = (np.maximum(0, gg))**2
        return val
    # ---- End of Nested Functions ----



    # %%%%    Optimization of Synthetic Model using PSO     %%%%
    c1 = 1.4
    c2 = 1.7
    
    # Cost function with constraints for optimization - Fixed: added x_obs
    CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg, x_obs)
                            + 1000 * (constrained1(x, A_mat) + 
                                      constrained2(x, A_mat)))
    
    MaxIt = 300
    nPoP = 40
    
    # Loop for independent runs
    n_runs = 2
    cost_uncrtn_list = []
    var_uncrtn_list = []


    all_best = np.zeros(n_runs)
    all_var = np.zeros((nVar, n_runs))
    err_enrgy = np.zeros((MaxIt, n_runs))


    # Start timer
    print(f"\n--- Starting PSO ({MaxIt} Iterations, {n_runs} Runs) ---")
    start_time = time.time()


    for ii in range(n_runs):
        print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
        # Calling the function for optimization using PSO - Fixed: capture all 6 returns
        bst_var, best_cost, iter_count, error_energy, tot_var, tot_cost = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
        
        all_best[ii] = best_cost
        all_var[:, ii] = bst_var
        
        run_len = len(error_energy)
        err_enrgy[0:run_len, ii] = error_energy
        if run_len < MaxIt:
            err_enrgy[run_len:, ii] = error_energy[-1]
        
        cost_uncrtn_list.extend(tot_cost)
        var_uncrtn_list.append(tot_var)


    # Stop timer
    end_time = time.time()
    print(f"\n--- PSO FINISHED ---")
    print(f"Total time: {end_time - start_time:.2f} seconds")


    # Combine uncertainty runs
    cost_uncrtn = np.array(cost_uncrtn_list)
    var_uncrtn = np.hstack(var_uncrtn_list)


    # Finding best model 
    val = np.min(all_best)
    id = np.argmin(all_best)
    
    best_var = all_var[:, id]
    best_error = err_enrgy[:, id]
    
    # Saving error energy data for plotting (noise-free version)
    np.savetxt('error_energy_model2_varying_wo', best_error)
            
    ## Plotting    
    x = best_var
    xx = x_obs
    
    xx1 = np.linspace(np.min(xx), np.max(xx), 40)
    
    # Depth profile from optimized Fourier coefficients
    yy_eval = A_mat @ x
    yy = yy_eval[0:len(yy_eval)//2]
    
    spline_func = CubicSpline(xx, yy)
    yy1 = spline_func(xx1)
    
    # Close polygonal form of depth profile 
    x1_poly = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
    y1_poly = np.concatenate([yy1, [0], [0]])
    
    # Gravity field for optimized depth profile 
    zz_eval = poly_gravityrho(xx, 0, x1_poly, y1_poly, density, t_leg, c_leg)
    
    # True model 
    plt.figure(2)
    
    # --- Bottom Subplot (Depth Profile) ---
    ax_depth = plt.subplot(2, 1, 2)
    
    xx_p = np.concatenate([[0], xx, [xx[-1]]])
    depth_p = np.concatenate([[0], depth, [0]])
    
    # Patch plot for true model 
    zd_p = density(depth_p)
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='True Model')
    plt.set_cmap('copper')
    
    # Optimized model 
    ax_depth.plot(xx1, yy1, linewidth=1.25, color='r', label='Best Model')
    
    ax_depth.invert_yaxis()
    
    # Create a manual colorbar for the varying density - Fixed: use norm_c
    norm_c = plt.Normalize(vmin=np.min(zd_p), vmax=np.max(zd_p))
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_depth, location='bottom')
    cbar.set_label('Density contrast (kg/m^3)')
    
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.legend(loc='lower right')
    ax_depth.set_title('Depth profile of synthetic basin (Model-2)')
    ax_depth.grid(True)


    # --- Top Subplot (Gravity Anomaly) ---
    ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    
    # Observed 
    ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
    # Inverted 
    ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
    # Axis labeling 
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title('Gravity anomaly for Model-2')
    ax_grav.legend(loc='lower right')
    ax_grav.grid(True)
    plt.setp(ax_grav.get_xticklabels(), visible=False)
    
    plt.tight_layout()
     
    ## RMSE Estimation 
    N_g = len(data)
    N_d = len(depth)
    
    # RMSE of given model 
    RMSE_g = np.sqrt(np.sum((data - zz_eval)**2) / N_g) / (np.max(data) - np.min(data))
    # RMSE of True model 
    RMSE_true = np.sqrt(np.sum((data - zz2)**2) / N_g) / (np.max(data) - np.min(data))
    # RMSE error for depth profile 
    RMSE_d = np.sqrt(np.sum((depth - yy)**2) / N_d) / (np.max(depth) - np.min(depth))
    
    print(f'RMSE in gravity field={RMSE_g}, and in depth profile={RMSE_d}')
    print(f'True RMSE in gravity field={RMSE_true}')


    # Uncertainty appraisal
    cnt = 0
    model_finall_list = []
    cost_finall_list = []
    
    for ii in range(len(cost_uncrtn)):
        # Checking for cost <= 40 (stricter threshold for noise-free)
        if cost_uncrtn[ii] <= 40:
            cnt += 1
            cost_finall_list.append(cost_uncrtn[ii])
            vall_1 = A_mat @ var_uncrtn[:, ii]
            model_finall_list.append(vall_1[0:len(vall_1)//2])


    if cnt > 3:
        cost_finall = np.array(cost_finall_list)
        model_finall = np.stack(model_finall_list, axis=1)


        # Finding minimum cost and corresponding variables
        v = np.min(cost_finall)
        p = np.argmin(cost_finall)
        best_model = model_finall[:, p]
        best_cost_unc = v
        
        [pc, Evalues, W] = pca_reduction(model_finall)
        
        # Plotting error topography
        x_pc = pc[0, :]
        y_pc = pc[1, :]
        
        # Create grid for interpolation
        try:
            xi = np.linspace(np.min(x_pc), np.max(x_pc), 100)
            yi = np.linspace(np.min(y_pc), np.max(y_pc), 100)
            xq, yq = np.meshgrid(xi, yi)
            
            vq = griddata((x_pc, y_pc), cost_finall, (xq, yq), method='cubic')
            
            plt.figure(3)
            plt.contourf(xq, yq, vq, levels=10)
            plt.set_cmap('jet')
            plt.colorbar(label='Relative Misfit (%)')
        
        except Exception as e:
            print(f"Could not create contour plot for uncertainty: {e}")
            plt.figure(3)
            
        true_model = depth
        # Cost for true model
        true_cost = (np.linalg.norm(zz2 - zz1) / np.linalg.norm(zz2)) * 100
        
        # Location of true model and best model in pca plane
        mean_model = np.mean(model_finall, axis=1)
        
        loc_best_model = W @ (best_model - mean_model)
        loc_true_model = W @ (true_model - mean_model)
        
        # Plotting true model and best model in pca plane
        plt.plot(loc_best_model[0], loc_best_model[1], 'r^', markersize=8, 
                 label=f'Best model (relative misfit {best_cost_unc:.2f}%)')
        plt.plot(loc_true_model[0], loc_true_model[1], 'gv', markersize=8, 
                 label=f'True model (relative misfit {true_cost:.2f}%)')
        
        # Axis labeling
        plt.xlabel('Principal component 1')
        plt.ylabel('Principal component 2')
        plt.title('Relative Misfit in PCA space Model-2 varying density, noise-free data')
        plt.legend(loc='best')
        
        # Printing the result
        print('\nFor noise-free problem')
        print(f'\tRelative misfit for Best model={best_cost_unc}')
        print(f'\tRelative misfit for True model={true_cost}')
        
    else:
        print(f"\nUncertainty Analysis: Not enough models found (found {cnt}) with cost <= 40.")


    # Show all plots at the end
    plt.show()


# Standard Python entry point
if __name__ == "__main__":
    main()
