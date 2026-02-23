import pysindy as ps
from scipy.integrate import solve_ivp
import numpy as np
from pysindy.feature_library import ConcatLibrary, CustomLibrary, PolynomialLibrary
from sklearn.metrics import r2_score

systems = {
    "bacres_dx": lambda x, y: 20 - x - (x * y) / (1 + 0.5 * x**2),
    "bacres_dy": lambda x, y: 10 - (x * y) / (1 + 0.5 * x**2),
    
    "barmag_dx": lambda x, y: 0.5 * np.sin(x - y) - np.sin(x),
    "barmag_dy": lambda x, y: 0.5 * np.sin(y - x) - np.sin(y),
    
    "glider_dx": lambda x, y: -0.05 * x**2 - np.sin(y),
    "glider_dy": lambda x, y: x - np.cos(y),
    
    "lv_dx": lambda x, y: 3 * x - 2 * x * y - x**2,
    "lv_dy": lambda x, y: 2 * y - x * y - y**2,
    
    "predprey_dx": lambda x, y: x * (4 - x - y / (1 + x)),
    "predprey_dy": lambda x, y: y * (x / (1 + x) - 0.075 * y),
    
    "shearflow_dx": lambda x, y: np.cos(x) / np.tan(y),
    "shearflow_dy": lambda x, y: (np.cos(y)**2 + 0.1 * np.sin(y)**2) * np.sin(x),
    
    "vdp_dx": lambda x, y: 10 * (y - (1 / 3) * (x**3 - x)),
    "vdp_dy": lambda x, y: -(1 / 10) * x,
    
    "linear_dx": lambda x, y: -0.1 * x + 2 * y,
    "linear_dy": lambda x, y: -2 * x - 0.1 * y,
    
    "cubic_dx": lambda x, y: -0.1 * x**3 + 2 * y**3,
    "cubic_dy": lambda x, y: -2 * x**3 - 0.1 * y**3,
    
    "exp_dx": lambda x, y: -y + np.exp(-x),
    "exp_dy": lambda x, y: x - np.exp(-y),

    "circular_dx":lambda x, y: -2 * np.pi / 5*y,
    "circular_dy":lambda x, y: 2 * np.pi / 5*x
        #  x = radius * np.cos(theta)
    #  y = radius * np.sin(theta)
}
# Initial conditions for each system
ICs = {
    "bacres": [10., 50.],
    "barmag": [np.pi, 0.5],  # TODO: Initial conditions can affect trajectory
    "glider": [0.5, 0.5],
    "lv": [-0.1, 0.1],
    "predprey": [5., 10.],
    "shearflow": [-1.4, -1.],
    "vdp": [0.1, 0.2],
    "linear": [1.5, 0.],
    "cubic": [1., 0.],
    "exp": [0.5, 0.5],
    "circular":[0 ,0]

}
def get_time(system):
    if system in ['circular', 'pendulum', 'spring', 'throw']:
        # Time spans for each system
        Ts = {
            "circular": 20,
            "pendulum": 8,
            "spring": 25,
        }

        # Sample rates for each system
        Sample_Rates = {
            "circular": 10,
            "pendulum": 25,
            "spring": 10,
        }
    elif system in ['linear', 'cubic', 'vdp', 'glider', 'exp']:
        # Time spans for each system
        Ts = {
            "glider": 25,
            "vdp": 20,
            "linear":20,
            "cubic": 25,
            "exp": 25,
        }

        # Sample rates for each system
        Sample_Rates = {
            "glider": 8,
            "vdp": 10,
            "linear": 10,
            "cubic": 8,
            "exp": 8,
        }
    elif system in ['rd_lo', 'rd_bru', 'rd_fhn', 'rd_water', 'flow1', 'flow2', 'flow3', 'flow4', 'vi_ah', 'vi_eit', 'vi_car', 'Ecoli', 'Nino', 'BZ', 'BZ2', 'Motion']:
        Ts = {
            "rd_lo": 20,
            "rd_bru": 40,
            "rd_fhn": 100,
            "rd_water": 101,
            "flow1": 8,
            "flow2": 11,
            "flow3": 11,
            "flow4": 11,
            "vi_ah": 20,
            "vi_eit": 60,
            "vi_car": 60,
            "Ecoli": 14,
            "BZ": 16,
            "BZ2": 30,
            "Nino": 695,
            "Motion": 11,
        }
        Sample_Rates = {
            "rd_lo": 50,
            "rd_bru": 25,
            "rd_fhn": 10,
            "rd_water": 1,
            "flow1": 40,
            "flow2": 40,
            "flow3": 40,
            "flow4": 40,
            "vi_ah": 1,
            "vi_eit": 1,
            "vi_car": 1,
            "Ecoli": 10,
            "BZ": 24,
            "BZ2": 30,
            "Nino": 1,
            "Motion": 30,
        }
    else:
        raise ValueError("Invalid system name")

    return Ts[system], Sample_Rates[system]

def symbolic_regression(system, X, threshold=0.1, alpha=0.05, lib_list=['poly-1', 'poly-2', 'sin']):
    Ts, Sample_Rates = get_time(system)

    library = []
    for lib in lib_list:
        if 'poly' in lib:
            degree = int(lib.split('-')[1])
            library.append(PolynomialLibrary(degree=degree))
        elif lib == 'cos':
            library.append(CustomLibrary(library_functions=[lambda x: np.cos(x)], function_names=[lambda x: f"cos({x})"]))
        elif lib == 'sin':
            library.append(CustomLibrary(library_functions=[lambda x: np.sin(x)], function_names=[lambda x: f"sin({x})"]))
        elif lib == 'exp':
            # library.append(CustomLibrary(library_functions=[lambda x: np.exp(x), lambda x: np.exp(-x)], function_names=[lambda x: f"exp({x})", lambda x: f"exp(-{x})"]))
            library.append(CustomLibrary(library_functions=[lambda x: np.exp(x)], function_names=[lambda x: f"exp({x})"]))
        else:
            raise ValueError(f"Unknown library function: {lib}")

    optimizer = ps.optimizers.STLSQ(threshold, alpha=alpha)
    feature_lib = ConcatLibrary(library)

    #model = ps.SINDy(optimizer=optimizer, feature_names=["x", "y"], feature_library=feature_lib)
    model = ps.SINDy(optimizer=optimizer, feature_library=feature_lib)  
    t = np.linspace(0, Ts, Ts*Sample_Rates)[:len(X)]  
    model.fit(X, t=t)


    score = model.score(X, t=t)
    length = [np.sum(np.abs(model.coefficients()[i])>0.) for i in range(2)]
    equation = model.equations()


    def f(t, z):
        return model.predict(z.reshape(1, -1)).flatten()
    
    def dynamics(t, state, system='bacres'):
        x, y = state
        func_dx, func_dy = systems[f'{system}_dx'], systems[f'{system}_dy']
        dxdt = func_dx(x, y)
        dydt = func_dy(x, y)
        return [dxdt, dydt]
    
    t = np.linspace(0, Ts, Ts*Sample_Rates)[:len(X)]   
    pred = np.zeros_like(X)
    pred[0] = X[0]
    sol = solve_ivp(f, (0, Ts), X[0], t_eval=t, method='BDF')
    if sol.success:
        pred = sol.y.T
    else:
        print("ODE solver failed!")
    
    if system in ["flow1","flow2","flow3","flow4", "rd_lo","rd_bru","rd_fhn","BZ","BZ2"]:
        return  score, length, equation, pred,0, 0


    t_eval_100 = np.linspace(0, Ts, Ts*Sample_Rates*5)[:100]
    t_eval_1000 = np.linspace(0, Ts, Ts*Sample_Rates*5)[:1000]

    pred_100=np.zeros_like(X)
    pred_1000=np.zeros_like(X)

    sol_pred_100 = solve_ivp(f, (0, Ts), ICs[system], t_eval=t_eval_100, method='BDF')
    
    if sol_pred_100.success:
        pred_100 = sol_pred_100.y.T
    else:
        print("ODE solver——100 failed!")
        return score, length, equation, pred,0, 0

    sol_pred_1000 = solve_ivp(f, (0, Ts), ICs[system], t_eval=t_eval_1000, method='BDF')
    if sol_pred_1000.success:
        pred_1000 = sol_pred_1000.y.T
    else:
        print("ODE solver-1000 failed!")

    sol_gt_100 = solve_ivp(dynamics, [0, Ts], ICs[system], t_eval=t_eval_100, method='BDF', args=(system,))
    if sol_gt_100.success:
        gt_100_data = sol_gt_100.y.T
    else:
        print("ODE solver gt-100 failed!")
        return score, length, equation, pred,0, 0
    
    sol_gt_1000 = solve_ivp(dynamics, [0, Ts], ICs[system], t_eval=t_eval_1000, method='BDF', args=(system,))

    if sol_gt_1000.success:
        gt_1000_data = sol_gt_1000.y.T
    else:
        print("ODE solver-1000 failed!")

    score_100 = r2_score(gt_100_data, pred_100)
    score_1000 = r2_score(gt_1000_data, pred_1000)
    return score, length, equation, pred,score_100, score_1000
