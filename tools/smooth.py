import numpy as np
from scipy.signal import savgol_filter


def smooth_trajectory(coords, mode='interp', window_length=5, polyorder=2):

    coords = np.array(coords)
    coords_x = savgol_filter(coords[:,0], window_length=window_length, polyorder=polyorder, mode=mode)
    coords_y = savgol_filter(coords[:,1], window_length=window_length, polyorder=polyorder, mode=mode)
    coords = np.column_stack((coords_x, coords_y))
    return coords


def correct_specified_points(coords, specified_points, mode='interp'):
    for point in specified_points:
        if mode == 'interp':
            if point+1 == coords.shape[0]:
                coords[point] = coords[point-1]
            elif coords[point-1].all() ==0:
                coords[point] = (coords[point-2] + coords[point+1]) / 2
            elif coords[point+1].all() ==0:
                coords[point] = (coords[point-1] + coords[point+2]) / 2
            else:
                coords[point] = (coords[point-1] + coords[point+1]) / 2
        elif mode == 'savgol':
            coords_x = savgol_filter(coords[:,0], window_length=5, polyorder=2, mode='interp')
            coords_y = savgol_filter(coords[:,1], window_length=5, polyorder=2, mode='interp')
            coords[point] = np.array([coords_x[point], coords_y[point]])
        elif mode == 'nearest':
            coords[point] = coords[point-1]
    
    return coords