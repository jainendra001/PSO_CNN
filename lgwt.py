# lgwt.py
#
# This script is for computing definite integrals using Legendre-Gauss 
# Quadrature. Computes the Legendre-Gauss nodes and weights  on an interval
# [a,b] with truncation order N
#
# Suppose you have a continuous function f(x) which is defined on [a,b]
# which you can evaluate at any x in [a,b]. Simply evaluate it at all of
# the values contained in the x vector to obtain a vector f. Then compute
# the definite integral using sum(f*w);
#
# Written by Greg von Winckel - 02/25/2004

import numpy as np

def lgwt(N, a, b):
    
    # MATLAB: N=N-1;
    N = N - 1
    
    # MATLAB: N1=N+1; N2=N+2;
    N1 = N + 1
    N2 = N + 2
    
    # MATLAB: xu=linspace(-1,1,N1)';
    # Use 1D NumPy arrays (easier than column vectors)
    xu = np.linspace(-1, 1, N1)

    # MATLAB: y=cos((2*(0:N)'+1)*pi/(2*N+2))+(0.27/N1)*sin(pi*xu*N/N2);
    k = np.arange(0, N1) # 0 to N
    y = (np.cos((2 * k + 1) * np.pi / (2 * N + 2)) + 
         (0.27 / N1) * np.sin(np.pi * xu * N / N2))

    # Legendre-Gauss Vandermonde Matrix
    # MATLAB: L=zeros(N1,N2);
    L = np.zeros((N1, N2))

    # Derivative of LGVM
    # MATLAB: Lp=zeros(N1,N2);
    # Note: Lp is only used as a 1D vector in the MATLAB code,
    # but we will stick to the original's 2D declaration for consistency.
    Lp = np.zeros((N1, N2))

    # Compute the zeros of the N+1 Legendre Polynomial
    # using the recursion relation and the Newton-Raphson method
    
    # MATLAB: y0=2;
    y0 = 2.0

    # Iterate until new points are uniformly within epsilon of old points
    # MATLAB: while max(abs(y-y0))>eps
    while np.max(np.abs(y - y0)) > np.finfo(float).eps:
        
        # MATLAB: L(:,1)=1;
        L[:, 0] = 1.0
        # MATLAB: Lp(:,1)=0;
        Lp[:, 0] = 0.0
        
        # MATLAB: L(:,2)=y;
        L[:, 1] = y
        # MATLAB: Lp(:,2)=1;
        Lp[:, 1] = 1.0
        
        # MATLAB: for k=2:N1
        for k_mat in range(2, N1 + 1): # k_mat goes 2, 3, ..., N1
            # Python index k_py = k_mat - 1
            # We write to column k_mat (Python index k_mat)
            
            # MATLAB: L(:,k+1)=( (2*k-1)*y.*L(:,k)-(k-1)*L(:,k-1) )/k;
            # (using k_mat as k)
            L[:, k_mat] = (( (2 * k_mat - 1) * y * L[:, k_mat - 1] - 
                             (k_mat - 1) * L[:, k_mat - 2] ) / k_mat)
        
        # MATLAB: Lp=(N2)*( L(:,N1)-y.*L(:,N2) )./(1-y.^2);   
        # MATLAB N1 index -> Python N1-1
        # MATLAB N2 index -> Python N2-1
        # Lp is 1D vector of derivatives at roots y
        Lp_1D = (N2 * (L[:, N1 - 1] - y * L[:, N2 - 1]) / (1 - y**2))
        
        # MATLAB: y0=y;
        y0 = y
        
        # MATLAB: y=y0-L(:,N2)./Lp;
        # L[:, N2] -> Python L[:, N2-1]
        y = y0 - L[:, N2 - 1] / Lp_1D
    
    # Linear map from[-1,1] to [a,b]
    # MATLAB: x=(a*(1-y)+b*(1+y))/2;      
    x = (a * (1 - y) + b * (1 + y)) / 2
    
    # Compute the weights
    # MATLAB: w=(b-a)./((1-y.^2).*Lp.^2)*(N2/N1)^2;
    w = (b - a) / ((1 - y**2) * Lp_1D**2) * (N2 / N1)**2
    
    return x, w