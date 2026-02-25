# ***************************************************************
# *** Python function for prismatic model with fixed density 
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

#Code for Comparative study of Prismatic model with present scheme for Model-1 
#(and Model-2)

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from matplotlib.patches import Polygon

# --- Import Custom Libraries ---
# (These .py files must be in the same directory)
try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from poly_gravityrho import poly_gravityrho
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import a required local file.")
    print(f"Make sure lgwt.py, poly_gravity.py, and poly_gravityrho.py are in the same folder.")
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

# --- First Model (from peaks(100)) ---
def run_model_1():
    print("--- Running Model 1 (Fixed Density) ---")
    plt.close('figure 1') # Close only figure 1 if it exists
    
    ##function for Synthetic Example of depth of the basin
    z_peaks = peaks(100)
    # MATLAB: z_peaks(71,:) -> Python: z_peaks[70,:]
    y_peaks = ((z_peaks[70, :]) + 0.5) * 200

    #synthetic depth and observation points
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    #plotting of x_obs vs. depth
    fig1, ax1 = plt.subplots(num=1)
    ax1.plot(x_obs, depth, 'r', linewidth=2, label='True Model')
    ax1.invert_yaxis() # set(gca,'Ydir','reverse')
    ax1.set_xlabel('Distance (m)')
    ax1.set_ylabel('Depth (m)')
    #title('True Model and Prismatic Approximation of depth profile for synthetic basin (Model 1)')

    #Finding Gravity field of the basin
    density = -800
    z_obs = 0 #height of observation point is in surface
    #polygonic profile of the basin
    xx1_poly = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1_poly = np.concatenate([depth, [0], [0]])
    zz1 = poly_gravity(x_obs, z_obs, xx1_poly, yy1_poly, density, t_leg, c_leg)
    

    #prismatic model
    #creating synthetic depth profile
    nn = 50 #number of prism
    xx1_prism = np.linspace(0, 5000, nn)
    spline_func = CubicSpline(x_obs, depth)
    yy1_prism = spline_func(xx1_prism)

    #loop for plotting all prisms along the depth profile
    grav = 0
    # Define the varying density function used in this loop
    density_rho_fn = lambda z: (-0.55 - 2.5e-3 * z) * 1000

    for ii in range(len(xx1_prism) - 1): # MATLAB 1:length-1 -> Python range(length-1)
        #vertices of each prism
        x1_loop = [xx1_prism[ii], xx1_prism[ii], xx1_prism[ii+1], xx1_prism[ii+1]]
        y1_loop = [0, yy1_prism[ii+1], yy1_prism[ii+1], 0]
        
        #plotting each prism
        # pgon=polyshape(x1,y1);
        # plot(pgon,'FaceColor','blue','FaceAlpha',0.1)
        poly_coords = np.column_stack((x1_loop, y1_loop))
        label = 'Stacked prisms' if ii == 0 else None # Label only the first prism
        prism_patch = Polygon(poly_coords, facecolor='blue', alpha=0.1, label=label)
        ax1.add_patch(prism_patch)
        
        #gravity anomaly for each prism at each observation points
        # NOTE: Original code uses poly_gravityrho here...
        zz11 = poly_gravityrho(x_obs, z_obs, x1_loop, y1_loop, density_rho_fn, t_leg, c_leg)
        #sum of gravity anomaly of each prism
        grav = grav + zz11
        
    #upper and lower limit for plotting window
    ax1.set_xlim(0, 5000)
    ax1.set_ylim(0, 1600)
    ax1.legend(loc='best')

    #initialization of loop
    nn = 5 #number of prism
    RMSE_g = 10.0
    
    #loop for prismatic model
    while RMSE_g >= 0.50: #(desired stopping criterion)
        nn = nn + 1 #Increament in number of prisms 
        xx1_while = np.linspace(0, 5000, nn)
        yy1_while = spline_func(xx1_while)
        
        #gravity field due to nn prisms
        grav_while = 0
        for ii in range(len(xx1_while) - 1):
            x1_wloop = [xx1_while[ii], xx1_while[ii], xx1_while[ii+1], xx1_while[ii+1]]
            y1_wloop = [0, yy1_while[ii+1], yy1_while[ii+1], 0]
            # NOTE: Original code uses poly_gravity (fixed density) here...
            zz11_while = poly_gravity(x_obs, z_obs, x1_wloop, y1_wloop, -800, t_leg, c_leg)
            grav_while = grav_while + zz11_while
            
        #RMSE error 
        N_g = len(grav_while)
        rmse_num = np.sqrt(np.sum((grav_while - zz1)**2) / N_g)
        rmse_den = np.max(grav_while) - np.min(grav_while)
        if rmse_den == 0: rmse_den = 1e-9 # Avoid division by zero
        RMSE_g = (rmse_num / rmse_den) * 100
        
        #printing RMSE for 8 prism
        if nn == 8:
            print(f'For n={nn} RMSE in gravity field={RMSE_g}.')
            
    #RMSE of Prismatic model having desired accuracy 
    print(f'For n={nn} RMSE in gravity field={RMSE_g}.')
    print("--- Model 1 Finished ---")

# --- Second Model (from peaks(200)) ---
def run_model_2():
    print("\n--- Running Model 2 (Fixed Density) ---")
    plt.close('figure 2') # Close only figure 2 if it exists
    
    ##function for Synthetic Example of depth of the basin
    z_peaks = peaks(200)
    # MATLAB: (51*2,:) -> (102,:) -> Python index 101
    # MATLAB: (9*2,:)  -> (18,:)  -> Python index 17
    yy = (z_peaks[101, :] * 450) + (np.abs(z_peaks[17, :]) * 450)
    
    # MATLAB: y_peaks=yy(74:200); -> Python index [73:200]
    y_peaks = yy[73:200]

    #synthetic depth and observation points
    x_obs = np.linspace(0, 5000, len(y_peaks))
    depth = y_peaks
    
    #t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    #plotting of x_obs vs. depth
    fig2, ax2 = plt.subplots(num=2)
    ax2.plot(x_obs, depth, 'r', linewidth=2, label='True Model')
    ax2.invert_yaxis() # set(gca,'Ydir','reverse')
    ax2.set_xlabel('Distance (m)')
    ax2.set_ylabel('Depth (m)')
    #title('True Model and Prismatic Approximation of depth profile for synthetic basin (Model 2)')

    #Finding Gravity field of the basin
    density = -800
    z_obs = 0 #height of observation point is in surface
    #polygonic profile of the basin
    xx1_poly = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1_poly = np.concatenate([depth, [0], [0]])
    zz1 = poly_gravity(x_obs, z_obs, xx1_poly, yy1_poly, density, t_leg, c_leg)
    

    #prismatic model
    #creating synthetic depth profile
    nn = 50 #number of prism
    xx1_prism = np.linspace(0, 5000, nn)
    spline_func = CubicSpline(x_obs, depth)
    yy1_prism = spline_func(xx1_prism)
    
    #loop for plotting all prisms along the depth profile
    grav = 0
    # Define the varying density function used in this loop
    density_rho_fn = lambda z: (-0.55 - 2.5e-3 * z) * 1000
    
    for ii in range(len(xx1_prism) - 1):
        #vertices of each prism
        x1_loop = [xx1_prism[ii], xx1_prism[ii], xx1_prism[ii+1], xx1_prism[ii+1]]
        y1_loop = [0, yy1_prism[ii+1], yy1_prism[ii+1], 0]
        
        #plotting each prism
        poly_coords = np.column_stack((x1_loop, y1_loop))
        label = 'Stacked prisms' if ii == 0 else None # Label only the first prism
        prism_patch = Polygon(poly_coords, facecolor='blue', alpha=0.1, label=label)
        ax2.add_patch(prism_patch)
        
        #gravity anomaly for each prism at each observation points
        # NOTE: Original code uses poly_gravityrho here...
        zz11 = poly_gravityrho(x_obs, z_obs, x1_loop, y1_loop, density_rho_fn, t_leg, c_leg)
        #sum of gravity anomaly of each prism
        grav = grav + zz11
        
    #upper and lower limit for plotting window
    ax2.set_xlim(0, 5000)
    ax2.set_ylim(0, 1900)
    ax2.legend(loc='best')

    #initialization of loop
    nn = 5 #number of prism
    RMSE_g = 10.0
    
    #loop for prismatic model
    while RMSE_g >= 0.50: #(desired stopping criterion)
        nn = nn + 1 #Increament in number of prisms 
        xx1_while = np.linspace(0, 5000, nn)
        yy1_while = spline_func(xx1_while)
        
        #gravity field due to nn prisms
        grav_while = 0
        for ii in range(len(xx1_while) - 1):
            x1_wloop = [xx1_while[ii], xx1_while[ii], xx1_while[ii+1], xx1_while[ii+1]]
            y1_wloop = [0, yy1_while[ii+1], yy1_while[ii+1], 0]
            # NOTE: Original code uses poly_gravity (fixed density) here...
            zz11_while = poly_gravity(x_obs, z_obs, x1_wloop, y1_wloop, -800, t_leg, c_leg)
            grav_while = grav_while + zz11_while
            
        #RMSE error 
        N_g = len(grav_while)
        rmse_num = np.sqrt(np.sum((grav_while - zz1)**2) / N_g)
        rmse_den = np.max(grav_while) - np.min(grav_while)
        if rmse_den == 0: rmse_den = 1e-9 # Avoid division by zero
        RMSE_g = (rmse_num / rmse_den) * 100
        
        #printing RMSE for 8 prism
        if nn == 8:
            print(f'For n={nn} RMSE in gravity field={RMSE_g}.')
            
    #RMSE of Prismatic model having desired accuracy 
    print(f'For n={nn} RMSE in gravity field={RMSE_g}.')
    print("--- Model 2 Finished ---")


# --- Main execution block ---
if __name__ == "__main__":
    run_model_1()
    run_model_2()
    
    # Show both figures (Fig 1 and Fig 2)
    plt.show()