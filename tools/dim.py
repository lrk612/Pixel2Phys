import cv2
import numpy as np
import skdim


def check_bootleneck(system):
    if system == 'flow2':
        X = np.load(f'data/Flow/processed/system2.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    else:
        X = np.load(f'data/figures/{system}/uv.npy') # T, C, H, W or N, T, C, H, W
        
        if system == 'rd_water':
            X = X[0]
    
    T, C, H, W = X.shape
    X = X.reshape((T, -1))
    
    # MLE
    mle = skdim.id.MLE()
    dim_mle = mle.fit_transform(X)

    return int(np.round(dim_mle))



if __name__ == '__main__':
    system = 'rd_water'
    print(check_bootleneck(system))