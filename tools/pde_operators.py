import numpy as np
from scipy.signal import savgol_filter

SYSTEM_CONFIGS = {
    'lo': {
        'data_file': 'data/PDE/lo.npy',
        'n_vars': 2, 'feature_names': ['u', 'v'],
        'dt': 0.05, 'dx': 20 / 64,
        'quantitative_idx': range(200, 400),
    },
    'fhn': {
        'data_file': 'data/PDE/fhn.npy',
        'n_vars': 2, 'feature_names': ['u', 'v'],
        'dt': 0.02, 'dx': 64 / (64 - 1),
        'quantitative_idx': range(250, 750),
    },
    'bruss': {
        'data_file': 'data/PDE/bruss.npy',
        'n_vars': 2, 'feature_names': ['u', 'v'],
        'dt': 0.02, 'dx': 64 / (64 - 1),
        'quantitative_idx': range(300, 600),
    },
    'sh': {
        'data_file': 'data/PDE/sh.npy',
        'n_vars': 1, 'feature_names': ['u'],
        'dt': 0.1, 'dx': 10 * np.pi / (64 - 1),
        'quantitative_idx': range(0, 200),
    },
    'ac': {
        'data_file': 'data/PDE/ac.npy',
        'n_vars': 1, 'feature_names': ['u'],
        'dt': 0.05, 'dx': 1 / (64 - 1),
        'quantitative_idx': range(0, 100),
    }
}

_loaded_data_cache = {}

def _load_and_prepare_data(system_name):
    """Helper to load and cache data to avoid redundant file reads."""
    if system_name in _loaded_data_cache:
        return _loaded_data_cache[system_name]

    config = SYSTEM_CONFIGS[system_name]
    trajectory = np.load(config['data_file'])
    data = trajectory[config['quantitative_idx']].transpose(2, 3, 0, 1)
    
    components = [data[..., i] for i in range(config['n_vars'])]
    
    _loaded_data_cache[system_name] = components
    return components

def _laplacian(U, dx):
    """Computes the N-dimensional Laplacian operator."""
    lap_x = (np.roll(U, 1, axis=0) + np.roll(U, -1, axis=0) - 2 * U) / dx**2
    if U.ndim > 1 and U.shape[1] > 1:
        lap_y = (np.roll(U, 1, axis=1) + np.roll(U, -1, axis=1) - 2 * U) / dx**2
        return lap_x + lap_y
    return lap_x

def _biharmonic(U, dx):
    """Computes the biharmonic operator (Laplacian of the Laplacian)."""
    return _laplacian(_laplacian(U, dx), dx)


def poly_term(system_name: str, expression: str):
    """
    Calculates any polynomial term based on a string expression.
    e.g., expression='u*v', 'u**2', 'v**3'
    """
    components = _load_and_prepare_data(system_name)
    config = SYSTEM_CONFIGS[system_name]
    
    # Create a local context for eval
    local_vars = {name: comp for name, comp in zip(config['feature_names'], components)}
    
    try:
        result = eval(expression, {}, local_vars)
        return result.flatten(), expression
    except Exception as e:
        raise ValueError(f"Could not evaluate expression '{expression}': {e}")


# --- Spatial Operator Terms ---
def laplacian_term(system_name: str):
    """
    Calculates the Laplacian for ALL variables in the system.
    Returns a list of flattened arrays and a list of corresponding names.
    """
    components = _load_and_prepare_data(system_name)
    config = SYSTEM_CONFIGS[system_name]
    dx = config['dx']
    SPATIAL_AXES = (0, 1) 

    
    values_list = []
    names_list = []
    
    for i, var_name in enumerate(config['feature_names']):
        component_to_diff = components[i]
        result = _laplacian(component_to_diff, dx)
        name = f"∆({var_name})"  
        
        values_list.append(result.flatten())
        names_list.append(name)
        
    return values_list, names_list

def biharmonic_term(system_name: str):
    """
    Calculates the Biharmonic operator for ALL variables in the system.
    Returns a list of flattened arrays and a list of corresponding names.
    """
    components = _load_and_prepare_data(system_name)
    config = SYSTEM_CONFIGS[system_name]
    dx = config['dx']
    
    values_list = []
    names_list = []

    for i, var_name in enumerate(config['feature_names']):
        component_to_diff = components[i]
        result = _biharmonic(component_to_diff, dx)
        name = f"∆²({var_name})"  
        
        values_list.append(result.flatten())
        names_list.append(name)
        
    return values_list, names_list



def collect_operators(system, operators):
    values, names = [], []
    for operator in operators:
        if operator.startswith('grad'):
            continue
        if operator not in ['laplacian', 'biharmonic']:
            try:
                value, name = poly_term(system, operator)
                values.append(value)
                names.append(name)
            except:
                continue
        elif operator == 'laplacian':
            value, name = laplacian_term(system)
            for v, n in zip(value, name):
                values.append(v)
                names.append(n)
        elif operator == 'biharmonic':
            value, name = biharmonic_term(system)
            for v, n in zip(value, name):
                values.append(v)
                names.append(n)

    return values, names



if __name__ == '__main__':
    system = 'LO'
    laplacian_values, laplacian_names = laplacian_term(system)
    biharmonic_values, biharmonic_names = biharmonic_term(system)
    
    print("--- Laplacian Results ---")
    for name, vals in zip(laplacian_names, laplacian_values):
        print(f"Calculated '{name}', shape: {vals.shape}")

    print("\n--- Biharmonic Results ---")
    for name, vals in zip(biharmonic_names, biharmonic_values):
        print(f"Calculated '{name}', shape: {vals.shape}")
