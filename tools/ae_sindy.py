import numpy as np
import torch
import torch.nn as nn


def compute_gradients(X, Y):
    B = X.shape[0]
    in_dim = X.shape[1]
    out_dim = Y.shape[1]

    dYdX = torch.zeros((B, out_dim, in_dim), device=X.device)

    for i in range(out_dim):
        grad_outputs = torch.zeros_like(Y, device=X.device)
        grad_outputs[:, i] = 1
        dydx_i = torch.autograd.grad(outputs=Y, inputs=X, grad_outputs=grad_outputs, create_graph=True)[0]
        dYdX[:, i, :] = dydx_i

    return dYdX

# SINDy Library
def sindy_library(z, latent_dim, poly_order, include_sine=False):
    library = [torch.ones(z.shape[0]).to(z.device)]

    for i in range(latent_dim):
        library.append(z[:,i])

    if poly_order > 1:
        for i in range(latent_dim):
            for j in range(i,latent_dim):
                library.append(z[:,i]*z[:,j])

    if poly_order > 2:
        for i in range(latent_dim):
            for j in range(i,latent_dim):
                for k in range(j,latent_dim):
                    library.append(z[:,i]*z[:,j]*z[:,k])

    if poly_order > 3:
        for i in range(latent_dim):
            for j in range(i,latent_dim):
                for k in range(j,latent_dim):
                    for p in range(k,latent_dim):
                        library.append(z[:,i]*z[:,j]*z[:,k]*z[:,p])

    if poly_order > 4:
        for i in range(latent_dim):
            for j in range(i,latent_dim):
                for k in range(j,latent_dim):
                    for p in range(k,latent_dim):
                        for q in range(p,latent_dim):
                            library.append(z[:,i]*z[:,j]*z[:,k]*z[:,p]*z[:,q])

    if include_sine:
        for i in range(latent_dim):
            library.append(torch.sin(z[:,i]))

    return torch.stack(library, dim=1)

def library_size(latent_dim, poly_order, include_sine=False):
    size = 1 + latent_dim

    if poly_order > 1:
        size += latent_dim*(latent_dim+1)//2

    if poly_order > 2:
        size += latent_dim*(latent_dim+1)*(latent_dim+2)//6

    if poly_order > 3:
        size += latent_dim*(latent_dim+1)*(latent_dim+2)*(latent_dim+3)//24

    if poly_order > 4:
        size += latent_dim*(latent_dim+1)*(latent_dim+2)*(latent_dim+3)*(latent_dim+4)//120

    if include_sine:
        size += latent_dim

    return size


class SINDyAutoencoder(nn.Module):
    def __init__(self, H, W, channels, latent_dim, order, include_sine, device):
        super(SINDyAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(channels*H*W, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, channels*H*W),
        )
        
        self.coefficients = nn.Parameter(torch.randn(library_size(latent_dim, order, include_sine), latent_dim) * 0.01)
        self.coef_mask = torch.ones_like(self.coefficients).to(device)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def update_mask(self, threshold=1e-2):
        self.coef_mask *= torch.abs(self.coefficients) > threshold
        self.coefficients.data *= self.coef_mask


def autoencoder_sindy(system, bottleneck, time_step, X, poly_order, include_sine):
    
    C, H, W = X.shape[1], X.shape[2], X.shape[3]

    if system == 'rd_water':
        X = X.reshape(X.shape[0], X.shape[1], -1)
        dXdt = np.gradient(X, axis=1) / time_step
        X = X.reshape(-1, X.shape[-1])
        dXdt = dXdt.reshape(-1, dXdt.shape[-1])
    else:
        X = X.reshape(X.shape[0], -1)
        dXdt = np.gradient(X, axis=0) / time_step
    
    X = torch.tensor(X, dtype=torch.float32, requires_grad=True).to('cuda')
    dXdt = torch.tensor(dXdt, dtype=torch.float32).to('cuda')
    
    model = SINDyAutoencoder(H, W, C, bottleneck, poly_order, include_sine, device='cuda').to('cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 10000):
        optimizer.zero_grad()
        
        z = model.encoder(X)
        dzdX = compute_gradients(X, z)
        X_hat = model.decoder(z)
        
        Theta = sindy_library(z, bottleneck, poly_order)
        dzdt = torch.matmul(Theta, model.coefficients*model.coef_mask)
        recons_loss = torch.mean((X - X_hat)**2)
        sindy_x_loss = torch.mean((torch.matmul(dzdX, dXdt.unsqueeze(-1)).squeeze(-1) - dzdt)**2)
        sparse_loss = torch.mean(torch.abs(model.coefficients*model.coef_mask))
        loss = recons_loss + 1e-2*sindy_x_loss + 1e-2*sparse_loss
        
        loss.backward()
        optimizer.step()
        
        if epoch % 1000 == 0:
            model.update_mask(threshold=1e-3)
        
        if epoch % 100 == 0:
            print(epoch, recons_loss.item(), sindy_x_loss.item(), sparse_loss.item())
            for i in range(bottleneck):
                print((model.coefficients*model.coef_mask)[:, i].detach().cpu().numpy().tolist())
            print()


    optimizer = torch.optim.Adam([model.coefficients], lr=1e-3)
    for epoch in range(500):
        optimizer.zero_grad()
        
        z = model.encoder(X)
        dzdX = compute_gradients(X, z)
        X_hat = model.decoder(z)
        
        Theta = sindy_library(z, bottleneck, poly_order)
        dzdt = torch.matmul(Theta, model.coefficients*model.coef_mask)
        recons_loss = torch.mean((X - X_hat)**2)
        sindy_x_loss = torch.mean((torch.matmul(dzdX, dXdt.unsqueeze(-1)).squeeze(-1) - dzdt)**2)
        loss = recons_loss + sindy_x_loss

        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(epoch, recons_loss.item(), sindy_x_loss.item(), sparse_loss.item())
            for i in range(bottleneck):
                print((model.coefficients*model.coef_mask)[:, i].detach().cpu().numpy().tolist())
            print()
    
    return model.encoder(X).detach().cpu().numpy(), model.coefficients*model.coef_mask



obs_dims = {'rd_lo': 100, 'rd_bru': 128, 'rd_water': 128}
channels = {'rd_lo': 2, 'rd_bru': 2, 'rd_water': 1}
time_steps = {"rd_lo": 0.02, "rd_bru": 0.04, "rd_water": 1}

def detect_field_trajectory_and_equation(system='linear', bottleneck=2, poly_order=2, include_sine=False):
    X = np.load(f'data/figures/{system}/uv.npy') # T, C, H, W or N, T, C, H, W
    
    if system == 'rd_water':
        X = X[0]
    
    xmax, xmin = X.max(axis=(0,2,3), keepdims=True), X.min(axis=(0,2,3), keepdims=True)
    X = (X - xmin) / (xmax - xmin) * 2 - 1  # Normalize to [-1, 1]

    autoencoder_sindy(system, bottleneck, time_steps[system], X, poly_order, include_sine)