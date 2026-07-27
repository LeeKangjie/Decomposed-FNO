"""HEMEW3D-specific implementation of a decomposed Fourier neural operator.

This code represents only one implementation. The idea introduced in
"D-FNO: A decomposed Fourier neural operator for large-scale parametric
partial differential equations" may also be implemented in other ways
"""

import os, sys
module_path = os.path.abspath(os.path.join('../../'))
if module_path not in sys.path:
    sys.path.append(module_path)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timeit import default_timer

from models.functions.utils_ffno import FeedForward, WNLinear


class FactorizedSpectralConv3d(nn.Module):
    def __init__(self, in_dim, out_dim, D1, D2, D3, modes_x, modes_y, modes_z, forecast_ff, backcast_ff,
                 fourier_weight, factor, ff_weight_norm,
                 n_ff_layers, layer_norm, use_fork, dropout):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.modes_z = modes_z
        self.D1 = D1
        self.D2 = D2
        self.D3 = D3
        self.use_fork = use_fork
        #self.conv_to_x = nn.Conv3d(1, 20, kernel_size=(1,32,32))
        #self.conv_to_y = nn.Conv3d(1, 20, kernel_size=(32,1,32))
        #self.conv_to_z = nn.Conv3d(1, 20, kernel_size=(32,32,1))  
        
        self.fourier_weight = fourier_weight
        
        if not self.fourier_weight:
            self.fourier_weight = nn.ParameterList([])
            for n_modes in [modes_x, modes_y, modes_z]:
                weight = torch.FloatTensor(in_dim, out_dim, n_modes, 2)
                param = nn.Parameter(weight)
                nn.init.xavier_normal_(param)
                self.fourier_weight.append(param)

        if use_fork:
            self.forecast_ff = forecast_ff
            if not self.forecast_ff:
                self.forecast_ff = FeedForward(
                    out_dim, factor, ff_weight_norm, n_ff_layers, layer_norm, dropout)

        self.backcast_ff = backcast_ff
        if not self.backcast_ff:
            self.backcast_ff = FeedForward(
                out_dim, factor, ff_weight_norm, n_ff_layers, layer_norm, dropout)

    def forward(self, fx,fy,fz):
        fx,fy,fz = self.forward_fourier(fx,fy,fz)

        fx = fx.permute(0, 2, 3, 1)
        bx = self.backcast_ff(fx)  # Transform the channel axis without changing the tensor shape.
        bx = bx.permute(0, 3, 1, 2)

        fy = fy.permute(0, 2, 3, 1)
        by = self.backcast_ff(fy)
        by = by.permute(0, 3, 1, 2)

        fz = fz.permute(0, 2, 3, 1)
        bz = self.backcast_ff(fz)
        bz = bz.permute(0, 3, 1, 2)

        return bx,by,bz
    
    def compl_mul1d(self, input, weights):
        # Shapes: (batch, in_channels, terms, modes) and
        # (in_channels, out_channels, modes, 1) -> (batch, out_channels, terms, modes).
        # The singleton j axis broadcasts without changing the result shape.
        return torch.einsum("bicy,ioyj->bocy", input, weights)
    '''
    def forward_fourier(self, x):  # Input shape: (batch, channels, x_size, y_size, z_size).
        # Reduce the spatial dimensions independently.
        Bd, Cd, dimx, dimy, dimz = x.shape
        x = x.reshape(Bd*Cd,1,dimx, dimy, dimz)

        fx = self.conv_to_x(x)
        fy = self.conv_to_y(x)
        fz = self.conv_to_z(x)

        fx = fx.reshape(Bd,Cd,-1,dimx)  # Shape: (batch, channels, terms, x_size).
        fy = fy.reshape(Bd,Cd,-1,dimy)  # Shape: (batch, channels, terms, y_size).
        fz = fz.reshape(Bd,Cd,-1,dimz)  # Shape: (batch, channels, terms, z_size).

        batchsize, channel, term, dimx = fx.shape#(bs,Cd,term,32)

        # Compute Fourier coefficients along the last spatial axis.
        x_ft = torch.fft.rfft(fx,dim=-1) #fx.dtype=torch.float32 x_ft.dtype=torch.complex64
        y_ft =torch.fft.rfft(fy,dim=-1)
        z_ft =torch.fft.rfft(fz,dim=-1)
        
        weights1=torch.view_as_complex(self.fourier_weight[0])
        weights2=torch.view_as_complex(self.fourier_weight[1])
        weights3=torch.view_as_complex(self.fourier_weight[2])

        # Multiply the retained Fourier modes; self.out_dim equals the model width.
        outx_ft = torch.zeros(batchsize, self.out_dim,  fx.size(-2), self.D1 // 2 + 1, dtype=torch.cfloat, device=fx.device)
        outx_ft[:, :, :,:self.modes_x] =  self.compl_mul1d(x_ft[:, :, :, :self.modes_x],weights1)

        outy_ft = torch.zeros(batchsize, self.out_dim,  fy.size(-2), self.D2 // 2 + 1, dtype=torch.cfloat, device=fy.device)
        outy_ft[:, :, :,:self.modes_y] =  self.compl_mul1d(y_ft[:, :, :,:self.modes_y], weights2)

        outz_ft = torch.zeros(batchsize, self.out_dim,  fz.size(-2), self.D3 // 2 + 1, dtype=torch.cfloat, device=fz.device)
        outz_ft[:, :, :,:self.modes_z] =  self.compl_mul1d(z_ft[:, :, :,:self.modes_z], weights3)

        # Return to physical space.
        fx = torch.fft.irfft(outx_ft, n=self.D1)  # Shape: (batch, channels, terms, D1); dtype: float32.
        fy = torch.fft.irfft(outy_ft, n=self.D2)  # Shape: (batch, channels, terms, D2).
        fz = torch.fft.irfft(outz_ft, n=self.D3)  # Shape: (batch, channels, terms, D3).

        # Form the outer product across the three spatial axes.
        x = torch.einsum("bcpi,bcpj,bcpk->bcijk", fx, fy, fz)

        return x
    '''
    def forward_fourier(self, fx,fy,fz):

        batchsize, channel, term, dimx = fx.shape#(bs,Cd,term,32)

        # Compute Fourier coefficients along the last spatial axis.
        x_ft = torch.fft.rfft(fx,dim=-1) #fx.dtype=torch.float32 x_ft.dtype=torch.complex64
        y_ft =torch.fft.rfft(fy,dim=-1)#(8,16,20,17)
        z_ft =torch.fft.rfft(fz,dim=-1)#(8,16,20,17),next(8,16,20,33),next(8,16,20,65),next(8,16,20,129)
        
        weights1=torch.view_as_complex(self.fourier_weight[0])#(16,16,16)
        weights2=torch.view_as_complex(self.fourier_weight[1])
        weights3=torch.view_as_complex(self.fourier_weight[2])
        weights1 = weights1.unsqueeze(-1)#(16,16,16,1)
        weights2 = weights2.unsqueeze(-1)#(16,16,16,1)
        weights3 = weights3.unsqueeze(-1)#(16,16,16,1)

        # Multiply the retained Fourier modes; self.out_dim equals the model width.
        outx_ft = torch.zeros(batchsize, self.out_dim,  fx.size(-2), self.D1 // 2 + 1, dtype=torch.cfloat, device=fx.device)#(8,16,20,17)
        outx_ft[:, :, :,:self.modes_x] =  self.compl_mul1d(x_ft[:, :, :, :self.modes_x],weights1)

        outy_ft = torch.zeros(batchsize, self.out_dim,  fy.size(-2), self.D2 // 2 + 1, dtype=torch.cfloat, device=fy.device)#(8,16,20,17)
        outy_ft[:, :, :,:self.modes_y] =  self.compl_mul1d(y_ft[:, :, :,:self.modes_y], weights2)

        outz_ft = torch.zeros(batchsize, self.out_dim,  fz.size(-2), self.D3 // 2 + 1, dtype=torch.cfloat, device=fz.device)
        outz_ft[:, :, :,:self.modes_z] =  self.compl_mul1d(z_ft[:, :, :,:self.modes_z], weights3)#(8,16,20,33),next(8,16,20,65),next(8,16,20,129),next(8,16,20,161)

        # Return to physical space.
        fx = torch.fft.irfft(outx_ft, n=self.D1)  # Shape: (batch, channels, terms, D1); dtype: float32.
        fy = torch.fft.irfft(outy_ft, n=self.D2)  # Shape: (batch, channels, terms, D2).
        fz = torch.fft.irfft(outz_ft, n=self.D3)  # Shape: (batch, channels, terms, D3).

        return fx,fy,fz

class ModifyDimensions3d(nn.Module):
    """Resize spatial axes from (S1, S2, S3) to (dim1, dim2, dim3)."""
    def __init__(self, dim1, dim2, dim3):
        super(ModifyDimensions3d,self).__init__()
        self.dim1 = int(dim1)
        self.dim2 = int(dim2)
        self.dim3 = int(dim3)

    def forward(self, x):
        ft = torch.fft.rfftn(x, dim=[-3,-2,-1], norm='forward')
        d1 = min(ft.shape[2]//2, self.dim1//2)
        d2 = min(ft.shape[3]//2, self.dim2//2)
        d3 = max(min(ft.shape[4]//2, self.dim3//2), 1)
        ft_u = torch.zeros((ft.shape[0], ft.shape[1], self.dim1, self.dim2, self.dim3//2+1), dtype=torch.cfloat, device=ft.device)
        ft_u[:, :, :d1, :d2, :d3] = ft[:, :, :d1, :d2, :d3]
        ft_u[:, :, -d1:, :d2, :d3] = ft[:, :, -d1:, :d2, :d3]
        ft_u[:, :, :d1, -d2:, :d3] = ft[:, :, :d1, -d2:, :d3]
        ft_u[:, :, -d1:, -d2:, :d3] = ft[:, :, -d1:, -d2:, :d3]
        x_out = torch.fft.irfftn(ft_u, s=(self.dim1, self.dim2, self.dim3), norm='forward')

        return x_out


class FFNO_3D(nn.Module):
    def __init__(self, list_D1, list_D2, list_D3, list_M1, list_M2, list_M3, width, input_dim, output_dim,
                 n_layers=4, factor=4, ff_weight_norm=True, n_ff_layers=2, layer_norm=False, padding=8):
        ''' I (Fanny) impose share_weight = False since we need different modes in different layers '''
        super().__init__()
        self.padding = padding  # Pad non-periodic spatial domains.
        self.width = width
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fourier_weight = None
        self.n_layers = n_layers
        
        self.P = WNLinear(input_dim, self.width, wnorm=ff_weight_norm)
        
        self.spectral_layers = nn.ModuleList([])
        self.modif_layers = nn.ModuleList([])
        for i in range(n_layers):
            self.spectral_layers.append(FactorizedSpectralConv3d(in_dim=width, out_dim=width, 
                                                                 D1=list_D1[i], D2=list_D2[i], D3=list_D3[i],
                                           modes_x=list_M1[i], modes_y=list_M2[i], modes_z=list_M3[i],
                                           forecast_ff=None, backcast_ff=None, fourier_weight=None, factor=factor, 
                                           ff_weight_norm=ff_weight_norm,
                                           n_ff_layers=n_ff_layers, layer_norm=layer_norm, use_fork=False, dropout=0.0))
            self.modif_layers.append(ModifyDimensions3d(list_D1[i], list_D2[i], list_D3[i]))

        #self.QE = nn.Sequential(
        #    WNLinear(self.width, 128, wnorm=ff_weight_norm),
        #    WNLinear(128, output_dim, wnorm=ff_weight_norm))
        
        #self.QN = nn.Sequential(
        #    WNLinear(self.width, 128, wnorm=ff_weight_norm),
        #    WNLinear(128, output_dim, wnorm=ff_weight_norm))
        
        self.QZ = nn.Sequential(
            WNLinear(self.width, 128, wnorm=ff_weight_norm),
            WNLinear(128, output_dim, wnorm=ff_weight_norm))
        
        self.conv_to_x = nn.Conv3d(1, 20, kernel_size=(1,32,32))#20
        self.conv_to_y = nn.Conv3d(1, 20, kernel_size=(32,1,32))
        self.conv_to_z = nn.Conv3d(1, 20, kernel_size=(32,32,1))  

        self.total_fourier_time = 0
        self.epoch_fourier_time = 0
        self.total_forward_time = 0
        self.epoch_forward_time = 0
    
    def reset_time(self):
        self.epoch_fourier_time = 0
        self.epoch_forward_time = 0
    
    def get_total_time(self):
        #return self.epoch_fourier_time,self.total_fourier_time
        #return self.epoch_fourier_time/self.epoch_forward_time,self.total_fourier_time/self.total_forward_time
        return self.total_fourier_time/self.total_forward_time,self.total_fourier_time#self.total_forward_time

    def forward(self, x):
        tstart_total = default_timer()
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.P(x)

        x = x.permute(0, 4, 1, 2, 3)
        if self.padding != 0:
            x = F.pad(x, [0, self.padding, 0, self.padding, 0, self.padding])

        Bd, Cd, dimx, dimy, dimz = x.shape  # (batch, channels, x_size, y_size, z_size).
        x = x.reshape(Bd*Cd,1,dimx, dimy, dimz)  # Merge the batch and channel axes.
        fx = self.conv_to_x(x)  # Shape: (batch * channels, terms, x_size, 1, 1).
        fy = self.conv_to_y(x)  # Shape: (batch * channels, terms, 1, y_size, 1).
        fz = self.conv_to_z(x)  # Shape: (batch * channels, terms, 1, 1, z_size).
        fx = fx.reshape(Bd,Cd,-1,dimx)  # Shape: (batch, channels, terms, x_size).
        fy = fy.reshape(Bd,Cd,-1,dimy)  # Shape: (batch, channels, terms, y_size).
        fz = fz.reshape(Bd,Cd,-1,dimz)  # Shape: (batch, channels, terms, z_size).

        tstart = default_timer()
        for i in range(self.n_layers):
            layer_s = self.spectral_layers[i]
            #layer_m = self.modif_layers[i]
            #b, _ = layer_s(x)
            #x = layer_m(x) + b      
            fx, fy, fz=layer_s(fx,fy,fz)
        tend=default_timer()
        self.epoch_fourier_time =tend-tstart
        self.total_fourier_time = self.total_fourier_time + self.epoch_fourier_time

        b = torch.einsum("bcpi,bcpj,bcpk->bcijk", fx, fy, fz)

        if self.padding != 0:
            b = b[..., :, :-self.padding, :-self.padding, :-self.padding]
        
        xf = b
        xf = xf.permute(0, 2, 3, 4, 1)
        
        #uE = self.QE(xf)
        #uN = self.QN(xf)
        uZ = self.QZ(xf)

        #return uE, uN, uZ
        tend_total=default_timer()
        self.epoch_forward_time=tend_total-tstart_total
        self.total_forward_time=self.total_forward_time+self.epoch_forward_time
        return uZ

    def get_grid(self, shape, device):
        batchsize, size1, size2, size3 = shape[0], shape[1], shape[2], shape[3]
        grid1 = torch.tensor(np.linspace(0, 1, size1), dtype=torch.float)
        grid1 = grid1.reshape(1, size1, 1, 1, 1).repeat(
            [batchsize, 1, size2, size3, 1])
        grid2 = torch.tensor(np.linspace(0, 1, size2), dtype=torch.float)
        grid2 = grid2.reshape(1, 1, size2, 1, 1).repeat(
            [batchsize, size1, 1, size3, 1])
        grid3 = torch.tensor(np.linspace(0, 1, size3), dtype=torch.float)
        grid3 = grid3.reshape(1, 1, 1, size3, 1).repeat(
            [batchsize, size1, size2, 1, 1])
        return torch.cat((grid1, grid2, grid3), dim=-1).to(device)
