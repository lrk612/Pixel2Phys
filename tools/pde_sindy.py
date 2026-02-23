import numpy as np
import pysindy as ps

from .pde_operators import SYSTEM_CONFIGS

import numpy as np
from .pde_operators import SYSTEM_CONFIGS, _load_and_prepare_data
def _time_derivative_spectral(U, dt, time_axis=2):
    shape = U.shape
    dims = U.ndim
    

    k_components = []
    for i in range(dims):
        step = dt if i == time_axis else 1.0  
        k = np.fft.fftfreq(shape[i], d=step) * 2 * np.pi
        k_components.append(k) 
    k_grids = np.meshgrid(*k_components, indexing='ij')
    time_operator_fourier = 1j * k_grids[time_axis]
    U_fourier = np.fft.fftn(U)
    U_t_fourier = time_operator_fourier * U_fourier
    U_t_real = np.fft.ifftn(U_t_fourier).real
    
    return U_t_real


def discover_pde_from_features(system: str, 
                               feature_values_list: list, 
                               feature_names_list: list,
                               threshold: float = 10.0,
                               alpha: float = 1e-5):
    """
    Performs sparse regression on a pre-computed feature matrix to discover a PDE.

    Args:
        system (str): The name of the system (e.g., 'LO', 'FHN').
        feature_values_list (list): A list of flattened 1D NumPy arrays, 
                                    where each array represents a candidate feature column.
        feature_names_list (list): A list of strings with the name of each feature.
        threshold (float): The sparsity threshold for the STLSQ optimizer.
        alpha (float): The L2 regularization parameter.

    Returns:
        dict: A dictionary containing the discovered equations and the model score.
    """
    config = SYSTEM_CONFIGS[system]

    # --- 1. Load data and compute the target time derivatives (Y_target) ---
    trajectory = np.load(config['data_file'])
    data = trajectory[config['quantitative_idx']].transpose(2, 3, 0, 1)
    components = [data[..., i] for i in range(config['n_vars'])]
    dt = config['dt']
    components_t = [ps.FiniteDifference(axis=2)._differentiate(c, t=dt) for c in components]
   
    
    #components_t = [_time_derivative_spectral(c, dt, time_axis=2) for c in components]
    Y_target = np.stack([ct.flatten() for ct in components_t], axis=1)


    # --- 2. Assemble the pre-computed feature matrix (Theta) ---
    if len(feature_values_list) != len(feature_names_list):
        raise ValueError("The number of feature value arrays and feature names must be the same.")
    
    Theta = np.stack(feature_values_list, axis=1)
    
    # --- 3. Use SINDy with IdentityLibrary for sparse regression ---
    identity_library = ps.IdentityLibrary()
    optimizer = ps.STLSQ(
        threshold=threshold,
        alpha=alpha,
        normalize_columns=True,
        max_iter=100
    )
    try:
        model = ps.SINDy(
            feature_library=identity_library,
            optimizer=optimizer,
            feature_names=feature_names_list
        )
    except:
        model = ps.SINDy(
            feature_library=identity_library,
            optimizer=optimizer,
        )
    
    try:
        model.fit(
            Theta, 
            x_dot=Y_target,
            feature_names=feature_names_list
        )
    except:
        model.fit(
            Theta, 
            x_dot=Y_target
        )

    score = model.score(Theta, x_dot=Y_target)
    equations = model.equations(precision=3)
    
    return {'equations': equations, 'score': score}