# # ***************************************************************
# # *** Python function for synthetic model-1 with fixed density distribution
# # *** Source Code is mainly written for research purposes. The codes are
# # *** having copyrights and required proper citations whenever it is used.
# # *** Originated by:
# # *** Mr. Arka Roy (email: arka.phy@gmail.com)
# # *** Dr. Chandra Prakash Dubey (email:p.dubey48@gmail.com)
# # *** Mr. M. Prasad (email:prasadgoud333@gmail.com)
# # *** Crustal Processes Group, National Centre for Earth Science Studies,
# # *** Ministry of Earth Sciences, Government of India
# # *** Thiruvanthapuram, Kerala, India
# # ****************************************************************

# # Final synthetic 1st model for gravity field and inversion
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.interpolate import CubicSpline, griddata

# # --- Import Custom Libraries ---
# # (These .py files must be in the same directory)
# try:
#     from lgwt import lgwt
#     from poly_gravity import poly_gravity
#     from WIPSO import WIPSO
#     from pca_reduction import pca_reduction
# except ImportError as e:
#     print(f"--- IMPORT ERROR ---")
#     print(f"Could not import a required local file.")
#     print(f"Make sure lgwt.py, poly_gravity.py, wipso.py, and pca_reduction.py are in the same folder.")
#     print(f"Details: {e}")
#     raise

# # --- Helper function to replicate MATLAB's 'peaks' ---
# def peaks(n=100):
#     """
#     Replication of MATLAB's peaks(n) function.
#     """
#     x = np.linspace(-3, 3, n)
#     y = np.linspace(-3, 3, n)
#     X, Y = np.meshgrid(x, y)
#     Z = (3 * (1 - X)**2 * np.exp(-(X**2) - (Y + 1)**2)
#          - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2)
#          - 1/3 * np.exp(-(X + 1)**2 - Y**2))
#     return Z

# # --- Main Script Logic ---
# def main():
#     plt.close('all')

#     ####    Creation of Synthetic Model and finding Gravity anomaly     %%%%
    
#     #function for Synthetic Example of depth of the basin
#     z_peaks = peaks(100)
#     # MATLAB 71st row -> Python index 70
#     y_peaks = ((z_peaks[70, :]) + 0.5) * 200

#     #t and c are Legendre Gaussian quadrature points for numerical integration
#     t_leg, c_leg = lgwt(10, 0, 1) 
    
#     #synthetic depth and observation points
#     x_obs = np.linspace(0, 5000, 100)
#     depth = y_peaks
    
#     #Finding Gravity field of the basin for density -800 kg/m^3
#     density = -800
#     z_obs = 0   #height of observation point is in surface
    
#     #Closed polygonic profile of the basin
#     xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
#     yy1 = np.concatenate([depth, [0], [0]])
    
#     #Gravity anomaly for fixed density model 
#     zz1 = poly_gravity(x_obs, z_obs, xx1, yy1, density, t_leg, c_leg)
#     zz2 = zz1.copy() # Save the noise-free data
    
#     #adding noise to anomaly having 0 mean and sqrt(0.25) standard deviation 
#     zz1 = zz1 + np.sqrt(0.25) * np.random.randn(*zz1.shape) + 0 #<----- this is the line to add the noise , so handle this
#     #for model without noise comment the line above. 
    
#     #Fourier coefficients for Gravity anomaly
#     TT = np.arange(1, 2 * len(zz1) + 1)
#     ll = (TT[-1] - TT[0]) / 2.0
    
#     #Gravity data for Fourier series 
#     grav_data = np.concatenate([zz1, zz1[::-1]]) # fliplr(zz1)
#     #Depth data for Fourier series 
#     depth_data = np.concatenate([depth, depth[::-1]]) # fliplr(depth)
    
#     #1st 100 Fourier Coefficients
#     n_coeffs = 100
#     aa_grv = np.zeros(n_coeffs)
#     bb_grv = np.zeros(n_coeffs)
#     vv_grv = np.zeros(n_coeffs + 1)
#     aa_dep = np.zeros(n_coeffs)
#     bb_dep = np.zeros(n_coeffs)
#     vv_dep = np.zeros(n_coeffs + 1)
#     wn_num = np.zeros(n_coeffs + 1)
    
#     for j_mat in range(1, n_coeffs + 1): # j_mat from 1 to 100
#       j_py = j_mat - 1 # j_py from 0 to 99
      
#       #coefficients for Gravity field 
#       ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
#       aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT) # np.trapz(y, x)
#       ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
#       bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
#       vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
      
#       #coefficients for Depth Profile  
#       dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
#       aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
#       dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
#       bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
#       vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
#       wn_num[j_mat] = j_mat * np.pi / ll
      
#     #normalization of Fourier Coefficients of Gravity anomaly 
#     vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
#     vv_grv = vv_grv / np.max(vv_grv)
    
#     #normalization of Fourier Coefficients of Depth Profile 
#     vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
#     vv_dep = vv_dep / np.max(vv_dep)
#     wn_num[0] = 0
    
#     #Plotting the Fourier Spectrum
#     plt.figure(1)
#     plt.subplot(2, 1, 1)
#     plt.semilogy(wn_num[0:51], vv_grv[0:51])
#     plt.semilogy(wn_num[0:51], 1e-2 * np.ones(51), 'k--')
#     plt.title('Fourier power spectrum for gravity anomaly')
#     plt.xlabel('Wavenumbers')
#     plt.ylabel('Amplitude')
    
#     plt.subplot(2, 1, 2)
#     plt.semilogy(wn_num[0:51], vv_dep[0:51])
#     plt.title('Fourier power spectrum for depth profile')
#     plt.xlabel('Wavenumbers')
#     plt.ylabel('Amplitude')
#     plt.tight_layout()

#     #selecting number of Fourier Coefficients    
#     indices = np.where(vv_grv >= 1e-2)[0]
#     if len(indices) == 0:
#         print("Warning: No Fourier coefficients found above threshold. Defaulting n=1.")
#         n = 1
#     else:
#         n = indices[-1] - 1 # find(..., 1, 'last')-1
#     if n < 1: n = 1 # Ensure n is at least 1
    
#     print(f'Number of parameters for Fourier coefficients of Depth profile = {n}')
#     data_x = x_obs #data for horizontal locations
#     data = zz1     #data for gravity anomaly  
    
#     #correlation coefficients
#     cc = np.corrcoef(vv_grv, vv_dep)
#     print(f'Correlation coefficients of power spectrum for gravity and depth profile is {cc[0, 1]}')

#     ## creating Fourier Transformation matrix for multiplication 
#     T = np.arange(1, 2 * len(data_x) + 1)
#     l = (T[-1] - T[0]) / 2.0
    
#     nVar = (2 * n + 1)
#     A_mat = np.zeros((len(T), nVar))

#     for i in range(len(T)):
#         T_i = T[i]
#         for j_py in range(nVar): # j_py goes 0 to 2*n
#             if j_py == 0:
#                 A_mat[i, j_py] = 0.5 # Constant term
#             elif j_py <= n:
#                 # Cosine terms (j_py = 1 to n)
#                 A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
#             else:
#                 # Sine terms (j_py = n+1 to 2*n)
#                 k = j_py - n # k goes 1 to n
#                 A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)
     
#     ## Problem Definition
    
#     # ---- Nested Objective functions and Constraints ----
#     # (Defined inside main() to access variables like 'density', 't_leg', etc.)
    
#     def myCostFunction(x, data, A_mat, t_leg, c_leg):
#          #observation points
#          xx = np.linspace(0, 5000, 100)
#          #40 linearly spaced data points
#          xx1 = np.linspace(np.min(xx), np.max(xx), 40)
         
#          yy1 = A_mat @ x # (A_mat*x')
#          yy = yy1[0:len(yy1)//2]
         
#          spline_func = CubicSpline(xx, yy)
#          yy1_interp = spline_func(xx1)
         
#          #close polygonal form of depth profile 
#          x1 = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
#          y1 = np.concatenate([yy1_interp, [0], [0]])
         
#          #gravity field for given depth profile 
#          zz1 = poly_gravity(xx, 0, x1, y1, -800, t_leg, c_leg)
         
#          #misfit functional
#          val = (np.linalg.norm(data - zz1) / np.linalg.norm(data)) * 100
#          return val

#     def constrained1(x, A_mat):
#          #depth profile
#          yy1 = A_mat @ x
#          yy = yy1[0:len(yy1)//2]
#          m_yy = np.min(yy)
#          #penalty barrier method for minimum bound 
#          gg = -m_yy
#          val = (np.maximum(0, gg))**2
#          return val

#     def constrained2(x, A_mat):
#          #depth profile
#          yy1 = A_mat @ x
#          yy = yy1[0:len(yy1)//2]
#          m_yy = np.max(yy)
#          #penalty barrier method for maximum bound 
#          gg = m_yy - 6000
#          val = (np.maximum(0, gg))**2
#          return val
#     # ---- End of Nested Functions ----


#     # %%%%    Optimization of Synthetic Model using PSO     %%%%
#     c1 = 1.4; c2 = 1.7
    
#     #Cost function with constraints for optimization
#     CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg)
#                             + 1000 * (constrained1(x, A_mat) + 
#                                       constrained2(x, A_mat)))
    
#     MaxIt = 10           #Maximum number of iterations
#     nPoP =  40            #Population size or swarm size
    
#     #Loop for 2 independent run
#     n_runs =1
#     cost_uncrtn_list = []
#     var_uncrtn_list = []

#     all_best = np.zeros(n_runs)
#     all_var = np.zeros((nVar, n_runs))
#     err_enrgy = np.zeros((MaxIt, n_runs))

#     for ii in range(n_runs):
#         print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
#         #Calling the function for optimization using PSO
#         # (Assuming WIPSO returns all 6 values)
#         bst_var, best_cost, iter_count, error_energy, tot_var, tot_cost = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
        
#         #Saving all best cost and parameters for each independent run 
#         all_best[ii] = best_cost
#         all_var[:, ii] = bst_var
        
#         run_len = len(error_energy)
#         err_enrgy[0:run_len, ii] = error_energy
#         if run_len < MaxIt: # Pad with last value if stopped early
#             err_enrgy[run_len:, ii] = error_energy[-1]
        
#         cost_uncrtn_list.extend(tot_cost)
#         var_uncrtn_list.append(tot_var)

#     # Combine uncertainty runs
#     cost_uncrtn = np.array(cost_uncrtn_list)
#     var_uncrtn = np.hstack(var_uncrtn_list)

#     #finding best model 
#     val = np.min(all_best)
#     id = np.argmin(all_best)
    
#     #Parameters for best Model 
#     best_var = all_var[:, id]
    
#     #error energy for best model 
#     best_error = err_enrgy[:, id]
    
#     #saving error energy data for plotting 
#     # save error_energy_mode1_fixed_w best_error -ascii
#     np.savetxt('error_energy_mode1_fixed_w', best_error)
            
#     ## Plotting    
#     # %%%%    Plotting the results for Optimization model    %%%%
#     x = best_var # Fourier coefficients for optimized model
#     xx = x_obs    # observation points
    
#     #gravity field at 40 discrete data points  
#     xx1 = np.linspace(np.min(xx), np.max(xx), 40)
    
#     #depth profile from optimized Fourier coefficients
#     yy_eval = A_mat @ x
#     yy = yy_eval[0:len(yy_eval)//2]
    
#     spline_func = CubicSpline(xx, yy)
#     yy1 = spline_func(xx1)
    
#     #close polygonal form of depth profile 
#     x1_poly = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
#     y1_poly = np.concatenate([yy1, [0], [0]])
    
#     #gravity field for optimized depth profile 
#     zz_eval = poly_gravity(xx, 0, x1_poly, y1_poly, density, t_leg, c_leg)
    
#     #true model 
#     plt.figure(2)
    
#     # --- Bottom Subplot (Depth Profile) ---
#     ax_depth = plt.subplot(2, 1, 2)
    
#     xx_p = np.concatenate([[0], xx, [xx[-1]]])
#     depth_p = np.concatenate([[0], depth, [0]])
    
#     #patch plot for true model 
#     zd_p = density * np.ones(len(depth_p))
#     ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='True Model')
#     plt.set_cmap('copper') # Set colormap for the figure
    
#     #optimized model 
#     ax_depth.plot(xx1, yy1, linewidth=1.25, color='r', label='Best Model')
    
#     ax_depth.invert_yaxis() # set(gca,'Ydir','reverse')
    
#     # Create a manual colorbar
#     norm_c = plt.Normalize(vmin=density, vmax=density)
#     sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
#     sm.set_array([])
#     c = plt.colorbar(sm, ax=ax_depth, location='bottom')
#     c.set_label('Density contrast (kg/m^3)')
    
#     ax_depth.set_xlabel('Distance (m)')
#     ax_depth.set_ylabel('Depth (m)')
#     ax_depth.legend(loc='lower right')
#     ax_depth.set_title('Depth profile of synthetic basin (Model-1)')
#     ax_depth.grid(True) # box on

#     # --- Top Subplot (Gravity Anomaly) ---
#     ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    
#     #Observed 
#     ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
#     #Inverted 
#     ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
#     #Axis lebeling 
#     ax_grav.set_ylabel('Gravity anomaly (mGal)')
#     ax_grav.set_title('Gravity anomaly for Model-1 ')
#     ax_grav.legend(loc='lower right')
#     ax_grav.grid(True) # box on
#     plt.setp(ax_grav.get_xticklabels(), visible=False) # Hide x-labels on top plot
    
#     plt.tight_layout()
     
#     ## RMSE Estimation 
#     N_g = len(data) #Number of Observation points 
#     N_d = len(depth) #Number of Observation points 
    
#     #RMSE of given model 
#     RMSE_g = np.sqrt(np.sum((data - zz_eval)**2) / N_g) / (np.max(data) - np.min(data))
#     #RMSE of True model 
#     RMSE_true = np.sqrt(np.sum((data - zz2)**2) / N_g) / (np.max(data) - np.min(data))
#     # RMSE error for depth profile 
#     RMSE_d = np.sqrt(np.sum((depth - yy)**2) / N_d) / (np.max(depth) - np.min(depth))
    
#     print(f'RMSE in gravity field={RMSE_g}, and in depth profile={RMSE_d}')
#     print(f'True RMSE in gravity field={RMSE_true}')

#     #Uncertainty appraisal
#     cnt = 0
#     model_finall_list = []
#     cost_finall_list = []
    
#     for ii in range(len(cost_uncrtn)):
#         #checking for cost less than 40
#         if cost_uncrtn[ii] <= 40:
#             cnt += 1
#             cost_finall_list.append(cost_uncrtn[ii])
#             # var_uncrtn is (nVar, N_total_particles)
#             vall_1 = A_mat @ var_uncrtn[:, ii]
#             model_finall_list.append(vall_1[0:len(vall_1)//2])

#     if cnt > 0:
#         cost_finall = np.array(cost_finall_list)
#         # model_finall shape: (n_depth_points, cnt)
#         model_finall = np.stack(model_finall_list, axis=1)

#         #finding minimum cost and corresponding variables
#         v = np.min(cost_finall)
#         p = np.argmin(cost_finall)
#         best_model = model_finall[:, p]
#         best_cost = v
        
#         [pc, Evalues, W] = pca_reduction(model_finall)
        
#         #plotting error topography
#         x_pc = pc[0, :]
#         y_pc = pc[1, :]
        
#         # Create grid for interpolation
#         try:
#             xi = np.linspace(np.min(x_pc), np.max(x_pc), 100)
#             yi = np.linspace(np.min(y_pc), np.max(y_pc), 100)
#             xq, yq = np.meshgrid(xi, yi)
            
#             # Interpolate using griddata
#             vq = griddata((x_pc, y_pc), cost_finall, (xq, yq), method='cubic')
            
#             plt.figure(3)
#             #contour plot
#             plt.contourf(xq, yq, vq, levels=10)
#             plt.set_cmap('jet')
#             plt.colorbar(label='Relative Misfit (%)')
        
#         except Exception as e:
#             print(f"Could not create contour plot for uncertainty: {e}")
#             print("This can happen if all models are collinear.")
#             plt.figure(3) # Create empty figure to avoid errors
            
#         true_model = depth # 1D array
#         #cost for true model
#         true_cost = (np.linalg.norm(zz2 - zz1) / np.linalg.norm(zz2)) * 100
        
#         #location of true model and best model in pca plane
#         # mean(model_finall,2) -> np.mean(model_finall, axis=1)
#         mean_model = np.mean(model_finall, axis=1) # Squeeze
        
#         loc_best_model = W @ (best_model - mean_model)
#         loc_true_model = W @ (true_model - mean_model)
        
#         #Plotting true model and best model in pca plane
#         plt.plot(loc_best_model[0], loc_best_model[1], 'r^', markersize=8, 
#                  label=f'Best model (relative misfit {best_cost:.2f}%)')
#         plt.plot(loc_true_model[0], loc_true_model[1], 'gv', markersize=8, 
#                  label=f'True model (relative misfit {true_cost:.2f}%)')
        
#         #Axis labelling
#         plt.xlabel('Principal component 1')
#         plt.ylabel('Principal component 2')
#         plt.title('Relative Misfit in PCA space Model-1 (fixed density), noisy data ')
#         plt.legend(loc='best')
        
#         #printing the result
#         print('\nFor noisy problem')
#         print(f'\tRelative misfit for Best model={best_cost}')
#         print(f'\tRelative misfit for True model={true_cost}')
        
#     else:
#         print("\nUncertainty Analysis: No models found with cost <= 40.")

#     # Show all plots at the end
#     plt.show()

# # Standard Python entry point
# if __name__ == "__main__":
#     main()








# ***************************************************************
# *** Python function for synthetic model-1 with fixed density distribution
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

# Final synthetic 1st model for gravity field and inversion
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, griddata
import time  # <--- [ADDED] Import time

# --- Import Custom Libraries ---
# (These .py files must be in the same directory)
try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from WIPSO import WIPSO
    from pca_reduction import pca_reduction
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import a required local file.")
    print(f"Make sure lgwt.py, poly_gravity.py, wipso.py, and pca_reduction.py are in the same folder.")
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

# --- Main Script Logic ---
def main():
    plt.close('all')

    ####    Creation of Synthetic Model and finding Gravity anomaly     %%%%
    
    #function for Synthetic Example of depth of the basin
    z_peaks = peaks(100)
    # MATLAB 71st row -> Python index 70
    y_peaks = ((z_peaks[70, :]) + 0.5) * 200

    #t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    #synthetic depth and observation points
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #Finding Gravity field of the basin for density -800 kg/m^3
    density = -800
    z_obs = 0   #height of observation point is in surface
    
    #Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    #Gravity anomaly for fixed density model 
    zz1 = poly_gravity(x_obs, z_obs, xx1, yy1, density, t_leg, c_leg)
    zz2 = zz1.copy() # Save the noise-free data
    
    #adding noise to anomaly having 0 mean and sqrt(0.25) standard deviation 
    zz1 = zz1 + np.sqrt(0.25) * np.random.randn(*zz1.shape) + 0 #<----- NOISY
    #for model without noise comment the line above. 
    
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
      aa_grv[j_py] = (1 / ll) * np.trapezoid(ss1, TT) # Fixed trapz
      ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
      bb_grv[j_py] = (1 / ll) * np.trapezoid(ss2, TT) # Fixed trapz
      vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
      
      #coefficients for Depth Profile  
      dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
      aa_dep[j_py] = (1 / ll) * np.trapezoid(dd1, TT) # Fixed trapz
      dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
      bb_dep[j_py] = (1 / ll) * np.trapezoid(dd2, TT) # Fixed trapz
      vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
      wn_num[j_mat] = j_mat * np.pi / ll
      
    #normalization of Fourier Coefficients of Gravity anomaly 
    vv_grv[0] = np.abs((1 / ll) * np.trapezoid(grav_data, TT)) # Fixed trapz
    vv_grv = vv_grv / np.max(vv_grv)
    
    #normalization of Fourier Coefficients of Depth Profile 
    vv_dep[0] = np.abs((1 / ll) * np.trapezoid(depth_data, TT)) # Fixed trapz
    vv_dep = vv_dep / np.max(vv_dep)
    wn_num[0] = 0
    
    #Plotting the Fourier Spectrum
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
    
    #correlation coefficients
    cc = np.corrcoef(vv_grv, vv_dep)
    print(f'Correlation coefficients of power spectrum for gravity and depth profile is {cc[0, 1]}')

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
    # (Defined inside main() to access variables like 'density', 't_leg', etc.)
    
    def myCostFunction(x, data, A_mat, t_leg, c_leg):
         #observation points
         xx = np.linspace(0, 5000, 100)
         #40 linearly spaced data points
         xx1 = np.linspace(np.min(xx), np.max(xx), 40)
         
         yy1 = A_mat @ x # (A_mat*x')
         yy = yy1[0:len(yy1)//2]
         
         spline_func = CubicSpline(xx, yy)
         yy1_interp = spline_func(xx1)
         
         #close polygonal form of depth profile 
         x1 = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
         y1 = np.concatenate([yy1_interp, [0], [0]])
         
         #gravity field for given depth profile 
         zz1 = poly_gravity(xx, 0, x1, y1, -800, t_leg, c_leg)
         
         #misfit functional
         val = (np.linalg.norm(data - zz1) / np.linalg.norm(data)) * 100
         return val

    def constrained1(x, A_mat):
         #depth profile
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.min(yy)
         #penalty barrier method for minimum bound 
         gg = -m_yy
         val = (np.maximum(0, gg))**2
         return val

    def constrained2(x, A_mat):
         #depth profile
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         m_yy = np.max(yy)
         #penalty barrier method for maximum bound 
         gg = m_yy - 6000
         val = (np.maximum(0, gg))**2
         return val
    # ---- End of Nested Functions ----


    # %%%%    Optimization of Synthetic Model using PSO     %%%%
    c1 = 1.4; c2 = 1.7
    
    #Cost function with constraints for optimization
    CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg)
                            + 1000 * (constrained1(x, A_mat) + 
                                      constrained2(x, A_mat)))
    
    MaxIt = 300           # <--- [MODIFIED] Set to 300 iterations
    nPoP =  40            #Population size or swarm size
    
    #Loop for 2 independent run
    n_runs = 2            # <--- [MODIFIED] Set to 1 run
    cost_uncrtn_list = []
    var_uncrtn_list = []

    all_best = np.zeros(n_runs)
    all_var = np.zeros((nVar, n_runs))
    err_enrgy = np.zeros((MaxIt, n_runs))

    # --- [ADDED] Start timer ---
    print(f"\n--- Starting Original PSO ({MaxIt} Iterations) ---")
    start_time = time.time() 

    for ii in range(n_runs):
        print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
        #Calling the function for optimization using PSO
        # (Assuming WIPSO returns all 6 values)
        bst_var, best_cost, iter_count, error_energy, tot_var, tot_cost = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
        
        #Saving all best cost and parameters for each independent run 
        all_best[ii] = best_cost
        all_var[:, ii] = bst_var
        
        run_len = len(error_energy)
        err_enrgy[0:run_len, ii] = error_energy
        if run_len < MaxIt: # Pad with last value if stopped early
            err_enrgy[run_len:, ii] = error_energy[-1]
        
        cost_uncrtn_list.extend(tot_cost)
        var_uncrtn_list.append(tot_var)

    # --- [ADDED] Stop timer ---
    end_time = time.time() 
    print(f"\n--- ORIGINAL PSO FINISHED ---")
    print(f"Total time: {end_time - start_time:.2f} seconds")
    # --- [END ADDED] ---

    # Combine uncertainty runs
    cost_uncrtn = np.array(cost_uncrtn_list)
    var_uncrtn = np.hstack(var_uncrtn_list)

    #finding best model 
    val = np.min(all_best)
    id = np.argmin(all_best)
    
    #Parameters for best Model 
    best_var = all_var[:, id]
    
    #error energy for best model 
    best_error = err_enrgy[:, id]
    
    #saving error energy data for plotting 
    np.savetxt('error_energy_mode1_fixed_w', best_error) #<-- Using noisy name
    # np.savetxt('error_energy_mode1_fixed_wo', best_error) #<-- Use this for non-noisy
            
    ## Plotting    
    # %%%%    Plotting the results for Optimization model    %%%%
    x = best_var # Fourier coefficients for optimized model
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
    zz_eval = poly_gravity(xx, 0, x1_poly, y1_poly, density, t_leg, c_leg)
    
    #true model 
    plt.figure(2)
    
    # --- Bottom Subplot (Depth Profile) ---
    ax_depth = plt.subplot(2, 1, 2)
    
    xx_p = np.concatenate([[0], xx, [xx[-1]]])
    depth_p = np.concatenate([[0], depth, [0]])
    
    #patch plot for true model 
    zd_p = density * np.ones(len(depth_p))
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='True Model')
    plt.set_cmap('copper') # Set colormap for the figure
    
    #optimized model 
    ax_depth.plot(xx1, yy1, linewidth=1.25, color='r', label='Best Model')
    
    ax_depth.invert_yaxis() # set(gca,'Ydir','reverse')
    
    # Create a manual colorbar
    norm_c = plt.Normalize(vmin=density, vmax=density)
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    c = plt.colorbar(sm, ax=ax_depth, location='bottom')
    c.set_label('Density contrast (kg/m^3)')
    
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.legend(loc='lower right')
    ax_depth.set_title('Depth profile of synthetic basin (Model-1)')
    ax_depth.grid(True) # box on

    # --- Top Subplot (Gravity Anomaly) ---
    ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    
    #Observed 
    ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
    #Inverted 
    ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
    #Axis lebeling 
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title('Gravity anomaly for Model-1 ')
    ax_grav.legend(loc='lower right')
    ax_grav.grid(True) # box on
    plt.setp(ax_grav.get_xticklabels(), visible=False) # Hide x-labels on top plot
    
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

    #Uncertainty appraisal
    cnt = 0
    model_finall_list = []
    cost_finall_list = []
    
    for ii in range(len(cost_uncrtn)):
        #checking for cost <= 50 (Relaxed threshold)
        if cost_uncrtn[ii] <= 50:
            cnt += 1
            cost_finall_list.append(cost_uncrtn[ii])
            # var_uncrtn is (nVar, N_total_particles)
            vall_1 = A_mat @ var_uncrtn[:, ii]
            model_finall_list.append(vall_1[0:len(vall_1)//2])

    if cnt > 3: # Need at least 4 points for griddata
        cost_finall = np.array(cost_finall_list)
        # model_finall shape: (n_depth_points, cnt)
        model_finall = np.stack(model_finall_list, axis=1)

        #finding minimum cost and corresponding variables
        v = np.min(cost_finall)
        p = np.argmin(cost_finall)
        best_model = model_finall[:, p]
        best_cost = v
        
        [pc, Evalues, W] = pca_reduction(model_finall)
        
        #plotting error topography
        x_pc = pc[0, :]
        y_pc = pc[1, :]
        
        # Create grid for interpolation
        try:
            xi = np.linspace(np.min(x_pc), np.max(x_pc), 100)
            yi = np.linspace(np.min(y_pc), np.max(y_pc), 100)
            xq, yq = np.meshgrid(xi, yi)
            
            # Interpolate using griddata
            vq = griddata((x_pc, y_pc), cost_finall, (xq, yq), method='cubic')
            
            plt.figure(3)
            #contour plot
            plt.contourf(xq, yq, vq, levels=10)
            plt.set_cmap('jet')
            plt.colorbar(label='Relative Misfit (%)')
        
        except Exception as e:
            print(f"Could not create contour plot for uncertainty: {e}")
            print("This can happen if all models are collinear.")
            plt.figure(3) # Create empty figure to avoid errors
            
        true_model = depth # 1D array
        #cost for true model
        true_cost = (np.linalg.norm(zz2 - zz1) / np.linalg.norm(zz2)) * 100
        
        #location of true model and best model in pca plane
        # mean(model_finall,2) -> np.mean(model_finall, axis=1)
        mean_model = np.mean(model_finall, axis=1) # Squeeze
        
        loc_best_model = W @ (best_model - mean_model)
        loc_true_model = W @ (true_model - mean_model)
        
        #Plotting true model and best model in pca plane
        plt.plot(loc_best_model[0], loc_best_model[1], 'r^', markersize=8, 
                 label=f'Best model (relative misfit {best_cost:.2f}%)')
        plt.plot(loc_true_model[0], loc_true_model[1], 'gv', markersize=8, 
                 label=f'True model (relative misfit {true_cost:.2f}%)')
        
        #Axis labelling
        plt.xlabel('Principal component 1')
        plt.ylabel('Principal component 2')
        plt.title('Relative Misfit in PCA space Model-1 (fixed density), noisy data ')
        plt.legend(loc='best')
        
        #printing the result
        print('\nFor noisy problem')
        print(f'\tRelative misfit for Best model={best_cost}')
        print(f'\tRelative misfit for True model={true_cost}')
        
    else:
        print(f"\nUncertainty Analysis: Not enough models found (found {cnt}) with cost <= 50.")

    # Show all plots at the end
    plt.show()

# Standard Python entry point
if __name__ == "__main__":
    main()