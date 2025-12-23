"""
Created on Tue Dec 23 12:52:23 2025

@author: felipe atenas
"""

import numpy as np
import matplotlib.pyplot as plt

def induce_convex_correlations(A, columns, weights, inplace=False):

    A = np.asarray(A)
    m, n = A.shape

    if not inplace:
        A = A.copy()

    if len(columns) != len(weights):
        raise ValueError("columns and weights must have the same length")

    for col_idx, w in zip(columns, weights):
        w = np.asarray(w)

        if w.ndim != 1 or w.size != n:
            raise ValueError("Each weight vector must have length n")

        if np.any(w < 0):
            raise ValueError("Weights must be nonnegative")

        if not np.isclose(np.sum(w), 1.0):
            raise ValueError("Weights must sum to 1 (convex combination)")

        # Convex combination of original columns
        A[:, col_idx] = A @ w

    return A

# -----------------------------
# Gradients
# -----------------------------

def grad_h(x, A, b):
    """Gradient of h(x) = 0.5 * ||Ax - b||^2"""
    return A.T @ (A @ x - b)


def grad_f(x, lambda2):
    """Gradient of f(x) = (lambda2 / 2) * ||x||^2"""
    return lambda2 * x


# -----------------------------
# Proximal operators
# -----------------------------

def soft_thresholding(z, thresh):
    """Soft-thresholding operator"""
    return np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)

def prox_g(z, gamma, lambda1):
    """Proximal operator of gamma * g"""
    return soft_thresholding(z, gamma * lambda1)

# -----------------------------
# MCP
# -----------------------------

def mcp_scalar(x,sigma,theta):
    
    abs_x = abs(x)
    
    if abs_x <= theta*sigma:
        return sigma*abs_x - 0.5*abs_x**2/theta
    else:
        # Constant region
        return theta*sigma**2 / 2
    
def mcp_val(x,sigma,theta):
    mcp_fn = np.vectorize(lambda xi: mcp_scalar(xi, sigma, theta))
    return np.sum(mcp_fn(x))
    
def prox_mcp_scalar(x, gamma, sigma, theta):

    abs_x = abs(x)

    # Case 1: small
    if abs_x < gamma*sigma:
        return 0.0

    # Case 2: moderate
    elif abs_x <= theta*sigma:
        return np.sign(x) * (abs_x - gamma*sigma) / (1.0 - gamma / theta)

    # Case 3: large
    else:
        return x
    

def prox_mcp(z, gamma, sigma, theta):

    # Vectorize the scalar prox computation
    prox = np.vectorize(lambda xi: prox_mcp_scalar(xi, gamma, sigma, theta))
    return prox(z)

# -----------------------------
# SCAD
# -----------------------------

def scad_scalar(x, sigma, a):

    abs_x = abs(x)
    
    if abs_x <= sigma:
        # Linear region
        return sigma * abs_x
    elif abs_x <= a * sigma:
        # Quadratic spline region
        return (-abs_x**2 + 2*a*sigma*abs_x - sigma**2) / (2*(a - 1))
    else:
        # Constant region
        return ((a + 1) * sigma**2) / 2


def scad_val(z, sigma, a):

    # Vectorize the scalar SCAD
    scad_fn = np.vectorize(lambda xi: scad_scalar(xi, sigma, a))
    return np.sum(scad_fn(z))

def prox_scad_scalar(x, tau, sigma, a):

    abs_x = abs(x)
    sign_x = np.sign(x)

    # threshold for first region
    t1 = (sigma * (a - 1 - tau + a * tau)) / (a - 1)
    # the outer boundary at a*sigma
    t2 = a * sigma

    if abs_x <= t1:
        # soft thresholding region
        return sign_x * max(abs_x - sigma, 0.0)
    elif abs_x <= t2:
        # SCAD intermediate region
        denom = (a - 1) - tau
        if denom == 0:
            # degenerate case; fallback to identity
            return x
        return ((a - 1) * x - sign_x * a * tau * sigma) / denom
    else:
        # large magnitude region: identity
        return x


def prox_scad(z, tau, sigma, a):

    prox_fn = np.vectorize(lambda xi: prox_scad_scalar(xi, tau, sigma, a))
    return prox_fn(z)

# -----------------------------
# Log
# -----------------------------

def log_scalar(x,sigma,theta):
    abs_x = abs(x)
    return sigma*np.log(theta*abs_x+1)/np.log(theta+1)
    
def log_val(x,sigma,theta):
    log_fn = np.vectorize(lambda xi: log_scalar(xi, sigma, theta))
    return np.sum(log_fn(x))

def prox_log(x,gamma,sigma,theta):
    k = gamma * sigma / np.log(theta + 1)
    out = np.zeros_like(x)
    bb = theta * np.abs(x) - 1
    discriminant = bb**2 - 4 * theta * (k * theta - np.abs(x))
    
    for j in range(len(x)):
        if discriminant[j] >= 0:
            c = np.sqrt(discriminant[j])
            z = (bb[j] + c)/(2 * theta)
            if gamma*log_scalar(z,sigma,theta) + 0.5*(z-np.abs(x[j]))**2 <= gamma*log_scalar(0.0,sigma,theta) + 0.5*x[j]**2:
                out[j] = z
            else:
                out[j] = 0.0
        else:
            out[j] = 0
    
    return out

def prox_f(z, gamma, lambda2):
    """Proximal operator of gamma * f"""
    return z / (1.0 + gamma * lambda2)

xx = np.linspace(-7.5, 7.5, 201)
gg = 1.1
tt = 3.5
plt.figure()
plt.rcParams.update({'font.size': 14})
plt.plot(xx,np.abs(xx),'k--', label=r"|x|", linewidth=2)
plt.plot(xx,np.array([mcp_scalar(xx[i],gg,tt) for i in range(len(xx))]),'r-', label="MCP", linewidth=2)
plt.plot(xx,np.array([scad_scalar(xx[i],gg,tt) for i in range(len(xx))]),'b-', label="SCAD", linewidth=2)
#plt.plot(xx,np.array([log_scalar(xx[i],gg,tt) for i in range(len(xx))]),'g-', label="Log", linewidth=2)
#plt.xlabel("Iteration", fontsize=20)
plt.ylabel("penalty", fontsize=14)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", borderaxespad=0)
plt.legend(fontsize=14)
plt.tight_layout()
plt.show()

#%%

# -----------------------------
# Objective function
# -----------------------------

def elastic_net_objective(x, A, b, lambda1, lambda2):
    data_term = 0.5 * np.linalg.norm(A @ x - b)**2
    l1_term = lambda1 * np.linalg.norm(x, 1)
    l2_term = 0.5 * lambda2 * np.linalg.norm(x)**2
    return data_term + l1_term + l2_term

def elastic_net_objective_mcp(x, A, b, lambda1, lambda2,sigma, theta):
    data_term = 0.5 * np.linalg.norm(A @ x - b)**2
    #abs_x = abs(x)
    #l1_term = 0.0
    #for i in range(len(x)):
     #   if abs_x[i] <= theta:
     #       l1_term += l1_term + sigma*abs_x[i] - 0.5*abs_x[i]**2/theta
     #   else:
     #       l1_term += l1_term + 0.5*theta*sigma**2
    #l1_term = lambda1 * np.linalg.norm(x, 1)
    l1_term = lambda1*mcp_val(x, sigma,theta) 
    l2_term = 0.5 * lambda2 * np.linalg.norm(x)**2
    return data_term + lambda1*l1_term + l2_term

def elastic_net_objective_scad(x, A, b, lambda1, lambda2, sigma, a):
    data_term = 0.5 * np.linalg.norm(A @ x - b)**2
    l1_term = lambda1*scad_val(x, sigma, a)
    l2_term = 0.5 * lambda2 * np.linalg.norm(x)**2
    return data_term + l1_term + l2_term

def elastic_net_objective_log(x, A, b, lambda1, lambda2, sigma, theta):
    data_term = 0.5 * np.linalg.norm(A @ x - b)**2
    l1_term = lambda1*log_val(x, sigma, theta)
    l2_term = 0.5 * lambda2 * np.linalg.norm(x)**2
    return data_term + l1_term + l2_term


# -----------------------------
# Davis–Yin splitting
# -----------------------------

def davis_yin_elastic_net(
    A, b,
    lambda1, lambda2,
    gamma, lam, alpha,
    x0,
    max_iter=1000,
    tol=1e-6
):

    x = x0.copy()
    history_val = []
    history_res = []

    for k in range(max_iter):
        # Compute gradients
        grad_f_x = grad_f(x, lambda2)
        grad_h_x = grad_h(x, A, b)

        # y_k update
        y = prox_g(
            x - gamma * grad_f_x - gamma * grad_h_x,
            gamma,
            lambda1
        )

        # Argument of prox_f
        z = (1.0 - lam) * x + gamma * grad_f_x + lam * y

        # x_{k+1} update
        x_new = (1.0 - alpha) * x + alpha * prox_f(z, gamma, lambda2)

        # Track objective
        obj = elastic_net_objective(x_new, A, b, lambda1, lambda2)
        history_val.append(obj)
        history_res.append(np.linalg.norm(x_new-x)/(np.linalg.norm(x)+1e-12))

        # Stopping criterion
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x)+1e-12) < tol:
            x = x_new
            break

        x = x_new

    return x, np.array(history_val), np.array(history_res)

def davis_yin_elastic_net_mcp(
    A, b,
    lambda1, lambda2,
    gamma, lam, alpha,
    sigma,theta,
    x0,
    max_iter=1000,
    tol=1e-6
):

    x = x0.copy()
    history_val = []
    history_res = []
    
    for k in range(max_iter):
        # Compute gradients
        grad_f_x = grad_f(x, lambda2)
        grad_h_x = grad_h(x, A, b)

        # y_k update
        y = prox_mcp(
            x - gamma * grad_f_x - gamma * grad_h_x,
            gamma*lambda1, 
            sigma,theta #theta > gamma
        )

        # Argument of prox_f
        z = (1.0 - lam) * x + gamma * grad_f_x + lam * y

        # x_{k+1} update
        x_new = (1.0 - alpha) * x + alpha * prox_f(z, gamma, lambda2)

        # Track objective
        obj = elastic_net_objective_mcp(x_new, A, b, lambda1, lambda2,sigma, theta)
        history_val.append(obj)
        history_res.append(np.linalg.norm(x_new-x)/(np.linalg.norm(x)+1e-12))

        # Stopping criterion
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + 1e-12) < tol:
            x = x_new
            break

        x = x_new

    return x, np.array(history_val), np.array(history_res)

def davis_yin_elastic_net_scad(
    A, b,
    lambda1, lambda2,
    gamma, lam, alpha,
    sigma, a, #tau is the stepsize gamma
    x0,
    max_iter=1000,
    tol=1e-6
):

    x = x0.copy()
    history_val = []
    history_res = []
    
    for k in range(max_iter):
        # Compute gradients
        grad_f_x = grad_f(x, lambda2)
        grad_h_x = grad_h(x, A, b)

        # y_k update
        y = prox_scad(
            x - gamma * grad_f_x - gamma * grad_h_x,
            gamma*lambda1,
            sigma,
            a
        )

        # Argument of prox_f
        z = (1.0 - lam) * x + gamma * grad_f_x + lam * y

        # x_{k+1} update
        x_new = (1.0 - alpha) * x + alpha * prox_f(z, gamma, lambda2)

        # Track objective
        obj = elastic_net_objective_scad(x_new, A, b, lambda1, lambda2,sigma, a)
        history_val.append(obj)
        history_res.append(np.linalg.norm(x_new-x)/(np.linalg.norm(x)+1e-12))

        # Stopping criterion
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x)+1e-12) < tol:
            x = x_new
            break

        x = x_new

    return x, np.array(history_val), np.array(history_res)

def davis_yin_elastic_net_log(
    A, b,
    lambda1, lambda2,
    gamma, lam, alpha,
    sigma, theta, #tau is the stepsize gamma
    x0,
    max_iter=1000,
    tol=1e-6
):

    x = x0.copy()
    history_val = []
    history_res = []
    
    for k in range(max_iter):
        # Compute gradients
        grad_f_x = grad_f(x, lambda2)
        grad_h_x = grad_h(x, A, b)

        # y_k update
        y = prox_log(
            x - gamma * grad_f_x - gamma * grad_h_x,
            gamma*lambda1,
            sigma,
            theta
        )

        # Argument of prox_f
        z = (1.0 - lam) * x + gamma * grad_f_x + lam * y

        # x_{k+1} update
        x_new = (1.0 - alpha) * x + alpha * prox_f(z, gamma, lambda2)

        # Track objective
        obj = elastic_net_objective_log(x_new, A, b, lambda1, lambda2,sigma, theta)
        history_val.append(obj)
        history_res.append(np.linalg.norm(x_new-x)/(np.linalg.norm(x)+1e-12))

        # Stopping criterion
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x)+1e-12) < tol:
            x = x_new
            break

        x = x_new

    return x, np.array(history_val), np.array(history_res)

def plot_convergence(objective_history, residual_history, str_title):

    iterations = np.arange(len(objective_history))

    plt.figure()
    plt.semilogy(iterations, objective_history)
    plt.xlabel("Iteration")
    plt.ylabel("Objective value")
    plt.title("Objective "+str_title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    plt.figure()
    plt.semilogy(iterations, residual_history)
    plt.xlabel("Iteration")
    plt.ylabel("Residual value")
    plt.title("Residual "+str_title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
def plot_sparsity(x, str_title, tol=1e-6):

    x = np.asarray(x)
    n = x.size
    indices = np.arange(n)

    # Identify zero and nonzero entries
    zero_mask = np.abs(x) < tol
    nonzero_mask = ~zero_mask

    plt.figure()

    # Plot zeros explicitly at y = 0
    plt.plot(indices[zero_mask],
             np.zeros(np.sum(zero_mask)),
             'o')

    # Plot vertical lines for nonzero entries
    for i in indices[nonzero_mask]:
        plt.vlines(i, 0.0, x[i])

    # Plot filled circles for nonzero entries
    plt.plot(indices[nonzero_mask],
             x[nonzero_mask],
             'o')

    plt.axhline(0.0)
    plt.xlabel("Index")
    plt.ylabel("Component value")
    #plt.title("Sparsity Pattern of Vector "+str_title)
    plt.grid(True)
    plt.tight_layout()
    plt.ylim(-18.5,25.5)
    plt.show()


if __name__ == "__main__":
    np.random.seed(30)

    m, n = 100, 50
    A_uncorr = np.random.randn(m, n)
    
    # Redefine columns 5 and 6 as convex combinations of columns 0–4
    w1 = np.zeros(n)
    w1[[0, 1, 2]] = [0.4, 0.3, 0.3]

    w2 = np.zeros(n)
    w2[[2, 3, 4]] = [0.2, 0.5, 0.3]

    A = induce_convex_correlations(
        A_uncorr,
        columns=[5, 6],
        weights=[w1, w2]
    )
    
    Lh = np.linalg.eigvalsh(A.T @ A)[-1] 
    np.random.seed(18)
    x_true_alt = np.random.randn(n)
    x_true = x_true_alt.copy()
    for i in range(len(x_true_alt)):
        if np.abs(x_true_alt[i]) < 0.75:
            x_true[i] = 0.0
        else:
            x_true[i] = 10*x_true_alt[i]
    plot_sparsity(x_true, 'true', tol=1e-6)
    b = A @ x_true + 0.01 * np.random.randn(m)
    
    theta = 3.5
    sigma = 1.0
    
    rho = np.min(np.array([1/theta,1/(theta-1),sigma*theta**2/np.log(theta+1)]))

    lambda1 = 0.5*0.66#0.1
    lambda2 = 0.5*0.33#0.05
    Lf = lambda2
    gamma = 0.9*np.minimum(1/(Lf+Lh),1/rho) #0.01
    lam = 1.0 #relaxation parameter
    
    
    L1 = 1.0 + (1.0 + gamma*(Lf+Lh))/(1 - gamma*rho)
    L2 = (1 + gamma*Lf + lam*L1)*np.maximum(1,gamma*Lf/(1-gamma*Lf)) + lam*L1 + gamma*Lf
    alpha = 0.9/L2

    np.random.seed(31)
    x0 = np.random.randn(n)

    x_sol, obj_hist, res_hist = davis_yin_elastic_net(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        x0,
        max_iter=2000
    )
    print("Final objective value l1:", obj_hist[-1])
    print("Final residual value l1:", res_hist[-1])
    plot_convergence(obj_hist,res_hist,"convex")
    plot_sparsity(x_sol,"convex")
    
    #%%
    #sigma=1.0
    
    #gamma = np.minimum(0.5/L,0.9*theta) 

    x_sol_mcp, obj_hist_mcp, res_hist_mcp = davis_yin_elastic_net_mcp(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, theta,
        x0,
        max_iter=1000
    )
    print("Final objective value mcp:", obj_hist_mcp[-1])
    print("\n Final residual value l1 mcp:", res_hist_mcp[-1])
    plot_convergence(obj_hist_mcp,res_hist_mcp,"mcp")
    plot_sparsity(x_sol_mcp,"mcp")
    
    #%%
    a = theta #3.7 #theta = 3.7 default
    #tau = 1
    #sigma = 0.5

    #gamma = np.minimum(0.9/L,a-1) 

    x_sol_scad, obj_hist_scad, res_hist_scad = davis_yin_elastic_net_scad(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, a,
        x_sol,
        max_iter=1000
    )
    print("/nFinal objective value scad:", obj_hist_scad[-1])
    print("Final residual value l1 scad:", res_hist_scad[-1])
    plot_convergence(obj_hist_scad,res_hist_scad,"scad")
    plot_sparsity(x_sol_scad,"scad")
    
    #%%
    #theta = 10 #theta = 3.7 default
    #tau = 1
    #sigma = 1

    #gamma = np.minimum(0.9/L,0.9*np.log(theta+1)/(sigma*theta**2)) 

    x_sol_log, obj_hist_log, res_hist_log = davis_yin_elastic_net_log(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, theta,
        x_sol,
        max_iter=2000
    )
    print("/nFinal objective value log:", obj_hist_log[-1])
    print("Final residual value l1 log:", res_hist_log[-1])
    plot_convergence(obj_hist_scad,res_hist_scad,"log")
    plot_sparsity(x_sol_log,"log")
    
    #%%
    
    loc_val = []
    
    x_sol_scad, obj_hist_scad, res_hist_scad = davis_yin_elastic_net_scad(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, a,
        x_sol,
        max_iter=1000
    )
    
    #print(scad_val(x_sol_scad, sigma, a))
    loc_val.append(obj_hist_scad[-1])#(scad_val(x_sol_scad, sigma, a))
    
    n_init = 999
    gamma = 0.9*np.minimum(1/(Lf+Lh),theta-1)
    #n_gam = 3
    #gam_L = np.array([0.1,0.5,0.99]) #np.linspace(0.1, 0.99,n_gam,endpoint=True)
    #
    for j in range(n_init):
        np.random.seed(2*j+1)
        x0 = x_sol +  10*np.random.randn(n)
        #for jj in range(n_gam):
                
        #gamma = gam_L[jj]*np.minimum(1/(Lf+Lh),theta-1) #gamma = np.minimum(0.9/L,a-1) # #np.minimum(gam_L[j]/L,a-1)
        x_sol_scad, obj_hist_scad, res_hist_scad = davis_yin_elastic_net_scad(
            A, b,
            lambda1, lambda2,
            gamma, lam, alpha,
            sigma, a,
            x0,
            max_iter=1000
            )
            #print(scad_val(x_sol_scad, sigma, a))
        loc_val.append(obj_hist_scad[-1])#(scad_val(x_sol_scad, sigma, a))
            
#%%
    threshold = elastic_net_objective_scad(x_true, A, b, lambda1, lambda2, sigma, theta)
    to_plot = loc_val#[:200]
    its = np.arange(len(to_plot))
    plt.figure()
    plt.plot(its, to_plot, '.')
    plt.axhline(y=threshold, color='tab:orange', linestyle='-', linewidth=2)
    plt.xlabel("Index of initial points")
    plt.ylabel("Final objective value")
    #plt.title("SCAD")
    plt.grid(True)
    plt.tight_layout()
    plt.show()    
    
#%% 
    
    count_scad = 0

    for item in loc_val:
        if item < threshold:
            count_scad += 1

    print(f"Number of entries below {threshold}: {count_scad}")
    print(f"Number of entries above {threshold}: {len(loc_val)-count_scad}")
#%%    
    count_scad2 = 0

    for item in loc_val:
        if item < 1.1*threshold:
            count_scad2 += 1

    print(f"Number of entries below {threshold}: {count_scad2}")
    print(f"Number of entries above {threshold}: {len(loc_val)-count_scad2}")

#%%

    loc_val_mcp = []
    
    gamma = 0.9*np.minimum(1/(Lf+Lh),1/rho)
    x_sol_mcp, obj_hist_mcp, res_hist_mcp = davis_yin_elastic_net_mcp(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, theta,
        x_sol,
        max_iter=1000
        )
    loc_val_mcp.append(obj_hist_mcp[-1])
    
    n_init = 999
    gamma = 0.9*np.minimum(1/(Lf+Lh),theta)
    #n_gam = 3
    #gam_L = np.array([0.1,0.5,0.99]) #np.linspace(0.05, 0.99,n_gam,endpoint=True)
    #
    for j in range(n_init):
        np.random.seed(2*j+1)
        x0 = x_sol +  10*np.random.randn(n)
        #for jj in range(n_gam):
                
            #gamma = gam_L[jj]*np.minimum(1/(Lf+Lh),theta) #gamma = np.minimum(0.9/L,a-1) # #np.minimum(gam_L[j]/L,a-1)
        x_sol_mcp, obj_hist_mcp, res_hist_mcp = davis_yin_elastic_net_mcp(
            A, b,
            lambda1, lambda2,
            gamma, lam, alpha,
            sigma, theta,
            x0,
            max_iter=1000
            )
            #print(scad_val(x_sol_scad, sigma, a))
        loc_val_mcp.append(obj_hist_mcp[-1])#(mcp_val(x_sol_mcp, sigma, theta))
#%%
    threshold_mcp = elastic_net_objective_mcp(x_true, A, b, lambda1, lambda2, sigma, theta)
    to_plot = loc_val_mcp#[:200]
    its = np.arange(len(to_plot))
    plt.figure()
    plt.plot(its, to_plot, '.')
    plt.axhline(y=threshold_mcp, color='tab:orange', linestyle='-', linewidth=2)
    plt.xlabel("Index of initial points")
    plt.ylabel("Final objective value")
    #plt.title("MCP")
    plt.grid(True)
    plt.tight_layout()
    plt.show()    
    
#%%   
    
    count_mcp = 0

    for item in loc_val_mcp:
        if item < threshold_mcp:
            count_mcp += 1

    print(f"Number of entries below {threshold}: {count_mcp}")
    print(f"Number of entries above {threshold}: {len(loc_val_mcp)-count_mcp}")

    count_mcp2 = 0

    for item in loc_val_mcp:
        if item < 1.1*threshold_mcp:
            count_mcp2 += 1

    print(f"Number of entries below {threshold}: {count_mcp2}")
    print(f"Number of entries above {threshold}: {len(loc_val_mcp)-count_mcp2}")
    
    # threshold_1 = 7.355
    # threshold_2 = 7.37
    # count_mcp_1 = 0
    # count_mcp_2 = 0

    # for item in loc_val_mcp:
    #     if item < threshold_1:
    #         count_mcp_1 += 1
    #     elif item < threshold_2:
    #         count_mcp_2 += 1

    # print(f"Number of entries below {threshold_1}: {count_mcp_1}")
    # print(f"Number of entries in between: {count_mcp_2}")
    # print(f"Number of entries above {threshold_2}: {len(loc_val)-count_mcp_1-count_mcp_2}")
    
#%%

    loc_val_log = []
    
    gamma = 0.9*np.minimum(1/(Lf+Lh),np.log(theta+1)/(sigma*theta**2))
    x_sol_log, obj_hist_log, res_hist_log = davis_yin_elastic_net_log(
        A, b,
        lambda1, lambda2,
        gamma, lam, alpha,
        sigma, theta,
        x_sol,
        max_iter=1000
        )
    loc_val_log.append(obj_hist_log[-1])
    
    n_init = 999 #333
    
    #n_gam = 3
    #gam_L = np.array([0.1,0.5,0.99]) #np.linspace(0.05, 0.99,n_gam,endpoint=True)
    #
    for j in range(n_init):
        np.random.seed(2*j+1)
        x0 = x_sol +  10*np.random.randn(n)
        #for jj in range(n_gam):
                
        #gamma = gam_L[jj]*np.minimum(1/(Lf+Lh),np.log(theta+1)/(sigma*theta**2)) #gamma = np.minimum(0.9/L,a-1) # #np.minimum(gam_L[j]/L,a-1)
        x_sol_log, obj_hist_log, res_hist_log = davis_yin_elastic_net_log(
            A, b,
            lambda1, lambda2,
            gamma, lam, alpha,
            sigma, theta,
            x0,
            max_iter=1000
            )
        #print(scad_val(x_sol_scad, sigma, a))
        loc_val_log.append(obj_hist_log[-1])#(mcp_val(x_sol_mcp, sigma, theta))

#%%
    threshold_log = elastic_net_objective_log(x_true, A, b, lambda1, lambda2, sigma, theta)
    to_plot = loc_val_log#[:200]
    its = np.arange(len(to_plot))
    plt.figure()
    plt.plot(its, to_plot, '.')
    #plt.axhline(y=threshold_log, color='tab:orange', linestyle='-', linewidth=2)
    plt.xlabel("Index of initial points")
    plt.ylabel("Final objective value")
    #plt.title("Log")
    plt.grid(True)
    plt.tight_layout()
    plt.show()    
 
    #%%
    count_log = 0

    for item in loc_val_log:
        if item < threshold_log:
            count_log += 1

    print(f"Number of entries below {threshold}: {count_log}")
    print(f"Number of entries above {threshold}: {len(loc_val_log)-count_log}")

    count_log2 = 0

    for item in loc_val_log:
        if item < 1.1*threshold_log:
            count_log2 += 1

    print(f"Number of entries below {threshold}: {count_log2}")
    print(f"Number of entries above {threshold}: {len(loc_val_log)-count_log2}")