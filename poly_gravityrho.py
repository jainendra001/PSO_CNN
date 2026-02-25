# ***************************************************************
# *** Python function for finding gravity anomaly of depth varying density distribution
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

def poly_gravityrho(x_obs, z_obs, x, z, rho, t, c):
    """
    poly_gravityrho calculates z component of gravity field for any polygon 
    shape 2d body having depth varying density contrast. This program based on line
    integral in anticlockwise direction using Gauss Legendre quadrature
    integral formula. For more detail go through Zhou 2008. 

    Inputs 
       x_obs = a vector containg observation points in x direction.
       z_obs = level at which we are calculating gravity field, positive along
               downward direction
       x     = the x coordinates of polygon body in counterclockwise direction. 
       z     = the z coordinates of polygon body in counterclockwise direction. 
       rho   = the depth varying density contrast as a function (lambda) of z.
       t     = Legendre Gaussian quadrature integral points.
       c     = Legendre Gaussian quadrature nodes.
    Outputs 
       grav= gravity field for given inputs in mGal Unit 
     Always keep in mind x & z should always be taken in counter clockwise
     direction, otherwise sign convention will create problem while running. 
    """

    # Ensure inputs are NumPy arrays for broadcasting
    x = np.asarray(x)
    z = np.asarray(z)
    t = np.asarray(t)
    c = np.asarray(c)
    x_obs = np.atleast_1d(x_obs) # Ensure x_obs is iterable

    n_poly = len(x) #length of the polygon
    
    # end point should be 1st point to close the integral
    x_closed = np.concatenate((x, [x[0]])) 
    z_closed = np.concatenate((z, [z[0]]))
    
    G = 6.67408e-11 # Gravitational constant in S.I
    
    # Pre-allocate output array
    grav = np.zeros_like(x_obs, dtype=float)
    
    # Pre-allocate array for integral segments
    value = np.zeros(n_poly)
    
    for i in range(len(x_obs)): # Loop for all observation points. 
        for j in range(n_poly): # Loop for line integral over all sides of polygon 

            z_delta = z_closed[j+1] - z_closed[j]

            # --- FIX: Check for horizontal lines ---
            # A horizontal line has z_delta = 0 and contributes 0 to vertical gravity.
            # This prevents a (NaN * 0) error.
            if z_delta == 0.0:
                value[j] = 0.0
                continue  # Skip to the next polygon segment
            # --- End of Fix ---

            ax1 = (x_closed[j] * (1 - t) + x_closed[j+1] * t - x_obs[i])
            ax2 = (z_closed[j] * (1 - t) + z_closed[j+1] * t - z_obs)

            rr = rho(ax2)

            # Handle divide-by-zero warnings safely
            with np.errstate(divide='ignore', invalid='ignore'):
                term = np.arctan(ax1 / ax2)

            ax = -2. * rr * G * term * z_delta

            # Convert any remaining NaNs (e.g., from 0/0) to 0
            value[j] = np.sum(c * np.nan_to_num(ax))
            
        #grav(i)=10^5*sum(value(:)); % Combined gravity field for all points. 
        grav[i] = 1e5 * np.sum(value)
        
    return grav