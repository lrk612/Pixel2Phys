import cv2
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import sympy
import os


class DynamicsFromStrings:
    def __init__(self, eq_strings, dt):
        """
        Args:
            eq_strings: list ["-0.133*x - 0.409*y", "0.550*x + 0.131*y"]
        """
        var_names = []
        for eq in eq_strings:
            if 'x' in eq and 'x' not in var_names:
                var_names.append('x')
            if 'y' in eq and 'y' not in var_names:
                var_names.append('y')
            if 'z' in eq and 'z' not in var_names:
                var_names.append('z')
        
        self.num_dims = len(eq_strings)
        self.var_names = var_names
        self.dt = dt


        symbols = sympy.symbols(var_names)
        

        self.numpy_eqs = []
        for eq_str in eq_strings:
   
            preprocessed_str = self._preprocess_equation(eq_str)
            
      
            expr = sympy.parsing.sympy_parser.parse_expr(preprocessed_str)
 
            numpy_func = sympy.lambdify(symbols, expr, 'numpy')
            self.numpy_eqs.append(numpy_func)

    def _preprocess_equation(self, eq_str: str) -> str:
        s = ' '.join(eq_str.split())
        s = s.replace('^', '**')
        s = re.sub(r'([a-zA-Z])\s+([a-zA-Z])', r'\1 * \2', s)
        s = re.sub(r'([+-]?\s*\d+\.?\d*)\s+([a-zA-Z]\w*)', r'\1 * \2', s)
        s = re.sub(r'([+-]?\s*\d+\.?\d*)\s+(1)(?!\.)', r'\1 * \2', s)
        s = s.replace('+ -', '-')
        
        return s

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 2:
            raise ValueError(f" {z.dim()} ")
        if z.shape[1] != self.num_dims:
            raise ValueError(f"({z.shape[1]})  ({self.num_dims}) ")
        if z.shape[0] < 3:
            raise ValueError(f" {z.shape[0]}.")
        

        dz_list = []
        for eq_func in self.numpy_eqs:
            dz_dim = eq_func(**z_vars)
            dz_dim = torch.tensor(dz_dim, dtype=torch.float32, device=z.device)
            dz_list.append(dz_dim)
        dzdt_equation = torch.stack(dz_list, dim=1)
        dzdt_data = (z[2:] - z[:-2]) / (2 * self.dt)
        dzdt_equation = dzdt_equation[1:-1]
        
        return dzdt_equation, dzdt_data



class Autoencoder(nn.Module):
    def __init__(self, channels, obs_dim, latent_dim, known_dynamics):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels*obs_dim*obs_dim, 128),
            nn.BatchNorm1d(128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.Tanh(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, channels*obs_dim*obs_dim),
            nn.Unflatten(-1, (channels, obs_dim, obs_dim))
        )
        
        self.known_dynamics = known_dynamics
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def equ_loss(self, z):
        if self.known_dynamics is None:
            return torch.tensor(0.0, device=z.device)
        dzdt_eq, dzdt_data = self.known_dynamics(z)
        return torch.mean((dzdt_eq - dzdt_data)**2)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def encode(self, x, path="",device='cuda'):
        # x: (T, C, H, W)
        x = torch.tensor(x, dtype=torch.float32).to(device)
        self.to(device)
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        

        max_epochs = 5000      
        patience = 20000         
        tol = 1e-5             
        best_loss = float('inf') 
        patience_counter = 0     
            
        epoch = 0
       
        while epoch < max_epochs:
            self.train() 
            optimizer.zero_grad() 
            x_hat, z = self.forward(x)
            
            data_loss = criterion(x_hat, x)
            equ_loss = self.equ_loss(z)     
            loss = data_loss + 0.01 * equ_loss 
            loss.backward()
            optimizer.step()
        
            if loss.item() < best_loss - tol:
                best_loss = loss.item() 
                patience_counter = 0     
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f'Convergence reached at epoch {epoch+1}. Stopping training.')
                break
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{max_epochs}], Total Loss: {loss.item():.6f}, Data Loss: {data_loss.item():.6f}, Equ Loss: {equ_loss.item():.6f}')
            
            epoch += 1
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        if path:
            torch.save(self.state_dict(), path)
            print(f"Model weights saved to {path}")
        

        self.eval()
        with torch.no_grad():
            x_hat, z = self.forward(x)


obs_dims = {'rd_lo': 100, 'rd_bru': 128, 'rd_fhn': 128, 'rd_water': 128, 'flow1': 128, 'flow2': 128, 'flow3': 128, 'flow4': 128, 'vi_ah': 128, 'vi_eit': 128, 'vi_car': 128, 'Ecoli': 128, 'Nino': 32, 'BZ': 128, 'BZ2': 128, 'Motion': 128}
channels = {'rd_lo': 2, 'rd_bru': 2, 'rd_fhn': 2, 'rd_water': 1, 'flow1': 1, 'flow2': 1, 'flow3': 1, 'flow4': 1, 'vi_ah': 2, 'vi_eit': 2, 'vi_car': 2, 'Ecoli': 1, 'Nino': 1, 'BZ': 1, 'BZ2': 1, 'Motion': 1}
dts = {'rd_lo': 0.02, 'rd_bru': 0.04, 'rd_fhn': 0.1, 'rd_water': 1.0, 'flow1': 0.025, 'flow2': 0.025, 'flow3': 0.025, 'flow4': 0.025, 'vi_ah': 1.0, 'vi_eit': 1.0, 'vi_car': 1.0, 'Ecoli': 0.1, 'Nino': 1, 'BZ': 1/24, 'BZ2': 1/30, 'Motion': 1/30}

def detect_field_trajectory(system='linear',path="", bottleneck=2, equations=None):
    if system == 'flow2':
        X = np.load(f'./data/Flow/processed/system2.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    elif system == 'flow1':
        X = np.load(f'./data/Flow/processed/system1.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    elif system == 'flow3':
        X = np.load(f'./data/Flow/processed/system3.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    elif system == 'flow4':
        X = np.load(f'./data/Flow/processed/system4.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    elif system == 'BZ':
        X = np.load(f'data/BZ/processed/BZ.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    elif system == 'BZ2':
        X = np.load(f'data/BZ2/processed/BZ2.npy')
        X = np.array([[cv2.resize(x[0], (128, 128))] for x in X])
    else:
        X = np.load(f'./data/figures/{system}/uv.npy')
        print(X.shape) # T, C, H, W or N, T, C, H, W
        if system in ['rd_water']:
            X = X[0]
        
    xmax, xmin = X.max(axis=(0,2,3), keepdims=True), X.min(axis=(0,2,3), keepdims=True)
    X = (X - xmin) / (xmax - xmin) * 2 - 1  # Normalize to [-1, 1]
    
    known_dynamics = DynamicsFromStrings(equations, dt=dts[system]) if equations else None
    
    ae = Autoencoder(channels=channels[system], obs_dim=obs_dims[system], latent_dim=bottleneck, known_dynamics=known_dynamics)
    return ae.encode(X, path=path, device='cuda')