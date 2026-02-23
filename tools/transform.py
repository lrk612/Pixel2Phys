import numpy as np


class Scaler:
    def __init__(self, min=None, max=None):
        self.min = min
        self.max = max
    
    def fit(self, x):
        self.min = x.min()
        self.max = x.max()
        return self
    
    def transform(self, x):
        zero_to_one = (x - self.min) / (self.max - self.min + 1e-8)
        return 2 * zero_to_one - 1
    
    def inverse_transform(self, x):
        zero_to_one = (x + 1) / 2
        return zero_to_one * (self.max - self.min) + self.min

def pixel_to_ground_truth(coord, system, W=500, H=500):
    """
    """
    FRAME_RADIUS = 1.2
    
    p_x, p_y = coord[:,0], coord[:,1]
    

    x_norm = (p_x / (W - 1)) * (2 * FRAME_RADIUS) - FRAME_RADIUS
    y_norm = ((H - 1 - p_y) / (H - 1)) * (2 * FRAME_RADIUS) - FRAME_RADIUS

    try:
        scaler_data = np.load(f"./data/figures/{system}/scaler.npz")
    except FileNotFoundError:
        print(f"Error: scaler.npz for system '{system}' not found.")
        return None, None
        
    scaler_x = Scaler(min=scaler_data['x'][0], max=scaler_data['x'][1])
    scaler_y = Scaler(min=scaler_data['y'][0], max=scaler_data['y'][1])
    x_gt = scaler_x.inverse_transform(x_norm)
    y_gt = scaler_y.inverse_transform(y_norm)
    
    return np.column_stack((x_gt, y_gt))