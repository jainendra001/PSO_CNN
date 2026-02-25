# # ***************************************************************
# # *** Python function for Weight improved Particle Swarm Optimization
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

# import numpy as np

# def WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2):
#     """
#     WIPSO calculates the optimized parameters (best_var) for a given 
#     objective function (CostFunction) using Particle Swarm Optimization.
    
#     Inputs:
#        CostFunction = Objective function of the optimization problem
#        nVar         = Number of parameters of the optimization problem
#        MaxIt        = Maximum Generations for PSO  
#        nPoP         = Number of particles of the swarm in PSO
#        c1           = cognitive component of PSO
#        c2           = social component of PSO

#     Outputs: 
#        best_var       = optimized parameters (1D array, shape (nVar,))
#        best_cost      = value of objective function for optimized parameters (scalar)
#        iter_count     = required number of generations for optimization (scalar)
#        error_energy   = Error energy after each generation (1D array, shape (iter_count,))
#        all_var        = history of best variables (2D array, shape (nVar, iter_count))
#        all_cost       = history of best costs (1D array, shape (iter_count,))
#     """

#     # Use 1D arrays for Python
#     VarSize = (nVar,)
#     VarMin = -np.ones(nVar)
#     VarMax = np.ones(nVar)

#     ## Parameters of PSO
#     w_min = 0.1
#     w_max = 0.9  # inertia coefficient

#     ## Initialization
#     # Use a list of dictionaries to replicate MATLAB's struct array
#     particles = []
#     for _ in range(nPoP):
#         particle = {
#             'Position': np.zeros(nVar),
#             'Velocity': np.zeros(nVar),
#             'Cost': np.inf,
#             'Best': {
#                 'Position': np.zeros(nVar),
#                 'Cost': np.inf
#             }
#         }
#         particles.append(particle)

#     # initial global best
#     GlobalBest = {
#         'Cost': np.inf,
#         'Position': np.zeros(nVar)
#     }

#     for i in range(nPoP):
#         # initialize position with random number from VarMin and VarMax
#         particles[i]['Position'] = np.random.rand(nVar) * (VarMax - VarMin) + VarMin
        
#         # Initialize Velocity
#         particles[i]['Velocity'] = np.zeros(VarSize)
        
#         # checking cost function value
#         particles[i]['Cost'] = CostFunction(particles[i]['Position'])
        
#         # update personal best
#         # Use .copy() to avoid reference issues
#         particles[i]['Best']['Position'] = particles[i]['Position'].copy()
#         particles[i]['Best']['Cost'] = particles[i]['Cost']
        
#         # Update global best
#         if particles[i]['Best']['Cost'] < GlobalBest['Cost']:
#             GlobalBest['Cost'] = particles[i]['Best']['Cost']
#             GlobalBest['Position'] = particles[i]['Best']['Position'].copy()

#     # Best cost value in each iterations
#     BestCost = np.zeros(MaxIt)
#     BestVar = np.zeros((MaxIt, nVar))
#     error_energy_hist = np.zeros(MaxIt)

#     ##  Main loop of PSO
#     # loop for each time steps
#     for it in range(MaxIt):
#         # Python 'it' is 0-based, so use 'it_mat' for 1-based math
#         it_mat = it + 1 
#         w = w_max - ((w_max - w_min) / MaxIt) * it_mat
        
#         # loop for all particles of the swarm
#         for i in range(nPoP):
#             # Update Velocity
#             r1 = np.random.rand(nVar)
#             r2 = np.random.rand(nVar)
            
#             particles[i]['Velocity'] = ( (w * particles[i]['Velocity'])
#                 + c1 * r1 * (particles[i]['Best']['Position'] - particles[i]['Position'])
#                 + c2 * r2 * (GlobalBest['Position'] - particles[i]['Position']) )
            
#             # Update Position
#             particles[i]['Position'] = particles[i]['Position'] + particles[i]['Velocity']
            
#             # cost for this iteration
#             particles[i]['Cost'] = CostFunction(particles[i]['Position'])
            
#             # Update Personal Best
#             if particles[i]['Cost'] < particles[i]['Best']['Cost']:
#                 particles[i]['Best']['Position'] = particles[i]['Position'].copy()
#                 particles[i]['Best']['Cost'] = particles[i]['Cost']
                
#                 # Update Global Best
#                 if particles[i]['Best']['Cost'] < GlobalBest['Cost']:
#                     GlobalBest['Cost'] = particles[i]['Best']['Cost']
#                     GlobalBest['Position'] = particles[i]['Best']['Position'].copy()
        
#         # Store Best Cost value
#         BestCost[it] = GlobalBest['Cost']
#         BestVar[it, :] = GlobalBest['Position']
        
#         # break the process if misfit achieved 0.01
#         if BestCost[it] < 0.01:
#             break
            
#         # printing the cost after each iterations 
#         print(f'After {it_mat} iterations Best Cost Value= {BestCost[it]:.7f}')  
        
#         # value for error energy plot
#         error_energy_hist[it] = BestCost[it]**2

#     # --- Prepare Outputs ---
    
#     # Get the actual number of iterations run
#     iter_count = it + 1 # it is 0-based index, so +1 gives count
    
#     # Final best values
#     best_var = GlobalBest['Position'] # 1D array (nVar,)
#     best_cost = GlobalBest['Cost']
    
#     # Slice history arrays to the actual number of iterations
#     error_energy = error_energy_hist[0:iter_count]
#     all_var = BestVar[0:iter_count, :].T  # Shape (nVar, iter_count)
#     all_cost = BestCost[0:iter_count]      # Shape (iter_count,)
    
#     return best_var, best_cost, iter_count, error_energy, all_var, all_cost

############################### this code works dont touch ######################################




# ***************************************************************
# *** Python function for Weight improved Particle Swarm Optimization
# *** (MODIFIED to accept an 'initial_guess' for warm-starting)
# ****************************************************************

import numpy as np

# --- [MODIFIED] --- Added 'initial_guess=None'
def WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2, initial_guess=None):
    """
    WIPSO calculates the optimized parameters (best_var) for a given 
    objective function (CostFunction) using Particle Swarm Optimization.
    
    Inputs:
       CostFunction = Objective function
       nVar         = Number of parameters
       MaxIt        = Maximum Generations
       nPoP         = Number of particles
       c1, c2       = PSO components
       initial_guess = (Optional) A 1D array (nVar,) to seed the swarm
    """

    VarSize = (nVar,)
    VarMin = -np.ones(nVar)
    VarMax = np.ones(nVar)

    ## Parameters of PSO
    w_min = 0.1
    w_max = 0.9  # inertia coefficient

    ## Initialization
    particles = []
    for _ in range(nPoP):
        particle = {
            'Position': np.zeros(nVar), 'Velocity': np.zeros(nVar), 'Cost': np.inf,
            'Best': { 'Position': np.zeros(nVar), 'Cost': np.inf }
        }
        particles.append(particle)

    GlobalBest = { 'Cost': np.inf, 'Position': np.zeros(nVar) }

    # --- [MODIFIED] ---
    # Check if we are doing a "warm start" or a "cold start"
    if initial_guess is not None:
        print("WIPSO: Received initial_guess. Seeding swarm in a tight cluster...")
        # Seed the swarm in a tight cluster around the initial guess
        for i in range(nPoP):
            # Add a tiny bit of random noise to the guess
            noise = (np.random.rand(nVar) - 0.5) * 0.01 # Very small noise
            particles[i]['Position'] = initial_guess + noise
            particles[i]['Velocity'] = np.zeros(VarSize)
            particles[i]['Cost'] = CostFunction(particles[i]['Position'])
            
            particles[i]['Best']['Position'] = particles[i]['Position'].copy()
            particles[i]['Best']['Cost'] = particles[i]['Cost']
            
            if particles[i]['Best']['Cost'] < GlobalBest['Cost']:
                GlobalBest['Cost'] = particles[i]['Best']['Cost']
                GlobalBest['Position'] = particles[i]['Best']['Position'].copy()
    else:
        # --- Original Random Initialization ---
        print("WIPSO: No initial_guess. Starting random swarm...")
        for i in range(nPoP):
            particles[i]['Position'] = np.random.rand(nVar) * (VarMax - VarMin) + VarMin
            particles[i]['Velocity'] = np.zeros(VarSize)
            particles[i]['Cost'] = CostFunction(particles[i]['Position'])
            particles[i]['Best']['Position'] = particles[i]['Position'].copy()
            particles[i]['Best']['Cost'] = particles[i]['Cost']
            
            if particles[i]['Best']['Cost'] < GlobalBest['Cost']:
                GlobalBest['Cost'] = particles[i]['Best']['Cost']
                GlobalBest['Position'] = particles[i]['Best']['Position'].copy()
    # --- [END MODIFIED] ---


    BestCost = np.zeros(MaxIt)
    BestVar = np.zeros((MaxIt, nVar))
    error_energy_hist = np.zeros(MaxIt)

    ##  Main loop of PSO
    for it in range(MaxIt):
        it_mat = it + 1 
        w = w_max - ((w_max - w_min) / MaxIt) * it_mat
        
        for i in range(nPoP):
# Update Velocity
            r1 = np.random.rand(nVar)
            r2 = np.random.rand(nVar)
            
            particles[i]['Velocity'] = ( (w * particles[i]['Velocity'])
                + c1 * r1 * (particles[i]['Best']['Position'] - particles[i]['Position'])
                + c2 * r2 * (GlobalBest['Position'] - particles[i]['Position']) )
            
            particles[i]['Position'] = particles[i]['Position'] + particles[i]['Velocity']
            particles[i]['Cost'] = CostFunction(particles[i]['Position'])
            
            if particles[i]['Cost'] < particles[i]['Best']['Cost']:
                particles[i]['Best']['Position'] = particles[i]['Position'].copy()
                particles[i]['Best']['Cost'] = particles[i]['Cost']
                
                if particles[i]['Best']['Cost'] < GlobalBest['Cost']:
                    GlobalBest['Cost'] = particles[i]['Best']['Cost']
                    GlobalBest['Position'] = particles[i]['Best']['Position'].copy()
        
        BestCost[it] = GlobalBest['Cost']
        BestVar[it, :] = GlobalBest['Position']
        
        if BestCost[it] < 0.01:
            print(f"Converged early at iteration {it_mat}")
            break
            
        print(f'After {it_mat} iterations Best Cost Value= {BestCost[it]:.7f}')  
        error_energy_hist[it] = BestCost[it]**2

    iter_count = it + 1 
    best_var = GlobalBest['Position']
    best_cost = GlobalBest['Cost']
    
    error_energy = error_energy_hist[0:iter_count]
    all_var = BestVar[0:iter_count, :].T
    all_cost = BestCost[0:iter_count]
    
    return best_var, best_cost, iter_count, error_energy, all_var, all_cost