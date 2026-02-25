# ***************************************************************
# *** Python function for parameter tuning of cognitive (c1) and social (c2) component of pso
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

#parameter tuning of cognitive (c1) and social (c2) component of pso
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.interpolate import CubicSpline

# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from WIPSO import WIPSO
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import 'lgwt', 'poly_gravity', or 'wipso'.")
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
    plt.close('all')

    #function for Synthetic Example of depth of the basin
    z_peaks = peaks(100)
    # MATLAB z_peaks(41,:) -> Python z_peaks[40,:]
    y_peaks = ((z_peaks[40, :]) + 1.5) * 200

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
    zz2 = zz1.copy()
    
    #Fourier coefficients for Gravity anomaly
    TT = np.arange(1, 2 * len(zz1) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    #Gravity data for Fourier series 
    grav_data = np.concatenate([zz1, zz1[::-1]])
    #Depth data for Fourier series 
    depth_data = np.concatenate([depth, depth[::-1]])
    
    #1st 100 Fourier Coefficients
    n_coeffs = 100
    aa_grv = np.zeros(n_coeffs)
    bb_grv = np.zeros(n_coeffs)
    vv_grv = np.zeros(n_coeffs + 1)
    aa_dep = np.zeros(n_coeffs)
    bb_dep = np.zeros(n_coeffs)
    vv_dep = np.zeros(n_coeffs + 1)

    for j_mat in range(1, n_coeffs + 1): # j_mat from 1 to 100
        j_py = j_mat - 1 # j_py from 0 to 99
        
        #coefficients for Gravity field 
        ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
        ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
        vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
      
        #coefficients for Depth Profile  
        dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
        aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
        # --- NOTE: Corrected potential typo from original MATLAB script ---
        # Original line 70 was: dd2=grav_data.*sin(j*pi*TT/ll);
        dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
        bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
        vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
      
    #normalization of Fourier Coefficients
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
    vv_dep = vv_dep / np.max(vv_dep)
    
    #selecting number of Fourier Coefficients for optimization   
    indices = np.where(vv_grv >= 1e-2)[0]
    if len(indices) == 0:
        n = 1 # Default
    else:
        n = indices[-1] - 1 # find(..., 1, 'last')-1
    if n < 1: n = 1
    
    data_x = x_obs
    data = zz1

    ## creating Fourier Transformation matrix for multiplication 
    T = np.arange(1, 2 * len(data_x) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = (2 * n + 1) # This is defined once and used in the nested functions
    A_mat = np.zeros((len(T), nVar))

    for i in range(len(T)):
        T_i = T[i]
        for j_py in range(nVar): # j_py goes 0 to 2*n
            if j_py == 0:
                A_mat[i, j_py] = 0.5
            elif j_py <= n:
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
            else:
                k = j_py - n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)
     
    ## Problem Definition
    
    # ---- Nested Objective functions and Constraints ----
    # Defined inside main() to access A_mat, t_leg, c_leg, data, etc.
    
    def myCostFunction(x, data, A_mat, t_leg, c_leg):
         xx = np.linspace(0, 5e3, 100)
         xx1 = np.linspace(np.min(xx), np.max(xx), 40)
         
         yy1 = A_mat @ x
         yy = yy1[0:len(yy1)//2]
         
         spline_func = CubicSpline(xx, yy)
         yy1_interp = spline_func(xx1)
         
         #close polygonal form of depth profile 
         # Note the hardcoded 5000 and 0
         x1 = np.concatenate([xx1, [5000], [0]])
         y1 = np.concatenate([yy1_interp, [0], [0]]) 
         
         #gravity field for depth profile 
         zz1_cost = poly_gravity(xx, 0, x1, y1, -800, t_leg, c_leg)
         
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

    #all parameters for c1 and c2 for tunning 
    # Use np.arange, adding a small amount to the end to ensure 2.0 is included
    cc1 = np.arange(1, 2.01, 0.1) 
    cc2 = np.arange(1, 2.01, 0.1)
    
    # Pre-allocate result matrices
    costt = np.zeros((len(cc1), len(cc2)))
    timee = np.zeros((len(cc1), len(cc2)))
    iterr = np.zeros((len(cc1), len(cc2)))
    
    #loop for varyng c1 and c2
    for ic1, c1 in enumerate(cc1):
        for ic2, c2 in enumerate(cc2):
            
            #Cost function with constraints for optimization
            CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg)
                                    + 1000 * (constrained1(x, A_mat) + 
                                              constrained2(x, A_mat)))
            
            # nVar defined earlier
            MaxIt = 300           #Maximum number of iterations
            nPoP =  40            #Population size or swarm size
            
            #Loop for 10 independent run
            # Array to store [cost, time, iter]
            all_best_runs = np.zeros((10, 3)) 
            
            for ii in range(10):
                start_time = time.time()
                
                # Assuming WIPSO returns 3 items as per MATLAB code
                best_var, best_cost, iter_count = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
                
                time_taken = time.time() - start_time
                
                all_best_runs[ii, 0] = best_cost
                all_best_runs[ii, 1] = time_taken
                all_best_runs[ii, 2] = iter_count
                
            #mean of all best cost, computation time and iteration count
            mean_beast = np.mean(all_best_runs, axis=0)
            
            costt[ic1, ic2] = mean_beast[0]
            timee[ic1, ic2] = mean_beast[1]
            iterr[ic1, ic2] = mean_beast[2]
            
            #printing results for all c1 and c2
            print(f'For c1={c1:.1f} and c2={c2:.1f}, best cost ={mean_beast[0]:.6f}, '
                  f'best time=={mean_beast[1]:.2f} and number of iteration={mean_beast[2]:.0f}')
    
    # You could now save or plot costt, timee, iterr
    # For example, to save the cost matrix:
    # np.savetxt("cost_tuning_results.txt", costt)


# Standard Python entry point
if __name__ == "__main__":
    main()