"""One possible implementation of a decomposed Fourier neural operator.

This code represents only one implementation. The idea introduced in
"D-FNO: A decomposed Fourier neural operator for large-scale parametric
partial differential equations" may also be implemented in other ways
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import time
import operator
from functools import reduce
from functools import partial

from timeit import default_timer
from utilities3 import *

torch.manual_seed(0)
np.random.seed(0)


################################################################
# Fourier layer
################################################################
    
class SpectralConv2d_DFNO(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3,D3):
        super(SpectralConv2d_DFNO, self).__init__()

        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to retain; at most floor(N / 2) + 1.
        self.modes2 = modes2
        self.modes3 = modes3
        self.D3 = D3

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 1, dtype=torch.cfloat))  # Shape: (32, 32, 12, 1).
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 1, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes2, 1, dtype=torch.cfloat))  # Shape: (32, 32, 12, 1).
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes2, 1, dtype=torch.cfloat))
        self.weights5 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes3, 1, dtype=torch.cfloat))
        self.weights6 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes3, 1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # Shapes: (batch, in_channels, terms, modes) and
        # (in_channels, out_channels, modes, 1) -> (batch, out_channels, terms, modes).
        # The singleton j axis broadcasts without changing the result shape.
        return torch.einsum("bicy,ioyj->bocy", input, weights)

    def forward(self, fx, fy, fz):
        # fx shape: (batch, channels, terms, x_size).
        # fy shape: (batch, channels, terms, y_size).
        # fz shape: (batch, channels, terms, z_size).
        batchsize = fx.shape[0]
       
        # Compute Fourier coefficients along the last spatial axis.
        x_ft = torch.fft.rfft(fx,dim=-1)  # Shape: (batch, channels, terms, x_size // 2 + 1).
        y_ft =torch.fft.rfft(fy,dim=-1)  # Shape: (batch, channels, terms, y_size // 2 + 1).
        z_ft =torch.fft.rfft(fz,dim=-1)

        # Multiply the retained Fourier modes; output tensors use complex64.
        outx_ft = torch.zeros(batchsize, self.out_channels,  fx.size(-2), fx.size(-1)//2+1, dtype=torch.cfloat, device=fx.device)  # rFFT stores the non-redundant half-spectrum.
        outx_ft[:, :, :,:self.modes1] =  self.compl_mul1d(x_ft[:, :, :, :self.modes1], self.weights1)  # Lowest-frequency modes.
        outx_ft[:, :, :,-self.modes1:] = self.compl_mul1d(x_ft[:, :, :,-self.modes1:], self.weights2)  # Highest stored modes.

        outy_ft = torch.zeros(batchsize, self.out_channels,  fy.size(-2), fy.size(-1)//2+1, dtype=torch.cfloat, device=fy.device)  # Shape: (batch, out_channels, terms, y_size // 2 + 1).
        outy_ft[:, :, :,:self.modes2] =  self.compl_mul1d(y_ft[:, :, :,:self.modes2], self.weights3)
        outy_ft[:, :, :,-self.modes2:] = self.compl_mul1d(y_ft[:, :, :,-self.modes2:], self.weights4)

        outz_ft = torch.zeros(batchsize, self.out_channels,  fz.size(-2), fz.size(-1)//2+1, dtype=torch.cfloat, device=fz.device)  # Shape: (batch, out_channels, terms, z_size // 2 + 1).
        outz_ft[:, :, :,:self.modes3] =  self.compl_mul1d(z_ft[:, :, :,:self.modes3], self.weights5)
        outz_ft[:, :, :,-self.modes3:] = self.compl_mul1d(z_ft[:, :, :,-self.modes3:], self.weights6)

        # Return to physical space; each output has shape
        # (batch, out_channels, terms, corresponding_spatial_size).
        fx = torch.fft.irfft(outx_ft, n=fx.size(-1))
        fy = torch.fft.irfft(outy_ft, n=fy.size(-1))
        # fz = torch.fft.irfft(outz_ft, n=self.D3)
        fz = torch.fft.irfft(outz_ft, n= fz.size(-1))

        return fx, fy, fz


class Conv1d_DFNO(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(Conv1d_DFNO, self).__init__()
        # Define a 1D convolution over the last axis.
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Input shape: (batch, channels, terms, length).
        batch_size, C, P, length = x.shape
        # Reshape to the Conv1d layout: (batch * terms, channels, length).
        x = x.permute(0, 2, 1, 3).reshape(batch_size * P, C, length)
        # Apply the convolution.
        x = self.conv1d(x)
        # Restore the layout: (batch, out_channels, terms, output_length).
        x = x.view(batch_size, P, -1, length).permute(0, 2, 1, 3)
        return x
    

class FNO2d(nn.Module):  # The load field may be used as a condition or omitted.
    def __init__(self, modes1, modes2, modes3,  width):
        super(FNO2d, self).__init__()

        """
        The overall network. It contains 4 layers of the Fourier layer.
        1. Lift the input to the desire channel dimension by self.fc0 .
        2. 4 layers of the integral operators u' = (W + K)(u).
            W defined by self.w; K defined by self.conv .
        3. Project from the channel space to the output space by self.fc1 and self.fc2 .
        
        input: the solution of the coefficient function and locations (a(x, y), x, y)
        input shape: (batchsize, x=s, y=s, c=3)
        output: the solution 
        output shape: (batchsize, x=s, y=s, c=1)
        """

        self.modes1 = modes1  # Modes retained along the first spatial axis.
        self.modes2 = modes2  # Modes retained along the second spatial axis.
        self.modes3 = modes3
        self.width = width  # Channel width produced by the lifting layer.
        #self.fc0 = nn.Linear(3, self.width)
        self.fc0 = nn.Linear(13, self.width)

        self.conv0 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2, self.modes3,8)
        self.conv1 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2, self.modes3,4)
        self.conv2 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2, self.modes3,2)
        self.conv3 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2, self.modes3,1)
        #self.conv4 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)
        #self.conv5 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)

        self.w0x = Conv1d_DFNO(self.width, self.width, 1)
        self.w0y = Conv1d_DFNO(self.width, self.width, 1)
        self.w0z = Conv1d_DFNO(self.width, self.width, 1)
        self.w1x = Conv1d_DFNO(self.width, self.width, 1)
        self.w1y = Conv1d_DFNO(self.width, self.width, 1)
        self.w1z = Conv1d_DFNO(self.width, self.width, 1)
        self.w2x = Conv1d_DFNO(self.width, self.width, 1)
        self.w2y = Conv1d_DFNO(self.width, self.width, 1)
        self.w2z = Conv1d_DFNO(self.width, self.width, 1)
        self.w3x = Conv1d_DFNO(self.width, self.width, 1)
        self.w3y = Conv1d_DFNO(self.width, self.width, 1)
        self.w3z = Conv1d_DFNO(self.width, self.width, 1)
        #self.w4x = Conv1d_DFNO(self.width, self.width, 1)
        #self.w4y = Conv1d_DFNO(self.width, self.width, 1)
        #self.w5x = Conv1d_DFNO(self.width, self.width, 1)
        #self.w5y = Conv1d_DFNO(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)
        #self.fc2 = nn.Linear(128, 2)

        # Method 1 introduced in DFNO_Arch_2D.
        self.term = 50  # Must match the number of components in the loaded data.
        self.conv_to_H11 = nn.Conv3d(1, self.term, kernel_size=(1, 64, 10))  # For solving the Navier-Stokes equations.
        self.conv_to_1W1 = nn.Conv3d(1, self.term, kernel_size=(64, 1, 10))
        self.conv_to_11L = nn.Conv3d(1, self.term, kernel_size=(64, 64, 1))           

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
        Bd, Hd, Wd,Ld = x.shape
        x = x.reshape(Bd,Hd,Wd,1,Ld).repeat([1,1,1,10,1])  # Repeat along the third spatial axis to set its output size to 10.
        # TODO: Method 5: lift first, then use convolution to reduce to 1D.
        grid = self.get_grid(x.shape, x.device)  # Shape: (batch, x_size, y_size, z_size, 3).
        x = torch.cat((x, grid), dim=-1)  # Append three coordinate features on the last axis.
        x = self.fc0(x)  # Shape: (batch, x_size, y_size, z_size, channels).
        x = x.permute(0, 4, 1, 2, 3)
        # Reduce each spatial axis separately with convolution.
        Bd, Cd, Hd, Wd,Ld = x.shape
        x = x.reshape(Bd*Cd,1,Hd, Wd, Ld)
        fx = self.conv_to_H11(x)  # Shape: (batch * channels, terms, x_size, 1, 1).
        fx = fx.reshape(Bd,Cd,-1,Hd)  # Shape: (batch, channels, terms, x_size).
        fy = self.conv_to_1W1(x)  # Shape: (batch * channels, terms, 1, y_size, 1).
        fy = fy.reshape(Bd,Cd,-1,Wd)  # Shape: (batch, channels, terms, y_size).
        fz = self.conv_to_11L(x)  # Shape: (batch * channels, terms, 1, 1, z_size).
        fz = fz.reshape(Bd,Cd,-1,Ld)  # Shape: (batch, channels, terms, z_size).
        

        fx1,fy1,fz1 = self.conv0(fx,fy,fz)#fx1(20,48,25,64), fy1(20,48,25,64), fz1(20,48,25,10)
        fx2 = self.w0x(fx)#fx2(20,48,25,64)
        fy2 = self.w0y(fy)#fy2(20,48,25,64)
        fz2 = self.w0z(fz)#fz2(20,48,25,10)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fz = fz1 + fz2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        fz = F.gelu(fz)
        

        fx1,fy1,fz1 = self.conv1(fx,fy,fz)
        fx2 = self.w1x(fx)
        fy2 = self.w1y(fy)
        fz2 = self.w1z(fz)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fz = fz1 + fz2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        fz = F.gelu(fz)
        '''
        tstart = default_timer()
        fx1,fy1 = self.conv4(fx,fy)
        tend=default_timer()
        self.total_fourier_time = self.total_fourier_time + (tend-tstart)           
        fx2 = self.w4x(fx)#
        fy2 = self.w4y(fy)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fx = F.gelu(fx)#+fx
        fy = F.gelu(fy)#+fy
        
        tstart = default_timer()
        fx1,fy1 = self.conv5(fx,fy)
        tend=default_timer()
        self.total_fourier_time = self.total_fourier_time + (tend-tstart)   
        fx2 = self.w5x(fx)#
        fy2 = self.w5y(fy)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fx = F.gelu(fx)#+fx
        fy = F.gelu(fy)#+fy
        '''

        fx1,fy1,fz1 = self.conv2(fx,fy,fz)
        fx2 = self.w2x(fx)
        fy2 = self.w2y(fy)
        fz2 = self.w2z(fz)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fz = fz1 + fz2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        fz = F.gelu(fz)
        
        fx1,fy1,fz1 = self.conv3(fx,fy,fz)       
        fx2 = self.w3x(fx)
        fy2 = self.w3y(fy)
        fz2 = self.w2z(fz)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fz = fz1 + fz2
        
        # Outer product: three (batch, channels, terms, axis_size) tensors produce
        # (batch, channels, x_size, y_size, z_size).
        x=torch.einsum("bcpi,bcpj,bcpk->bcijk", fx, fy, fz)
        
        # x = x[..., :-1, :-1]  # Remove the padded region.
        x = x.permute(0, 2, 3, 4, 1)  # Move channels to the last axis.
        x = self.fc1(x)  # Set the last axis to 128 features.
        x = F.gelu(x)
        x = self.fc2(x)  # Set the last axis to one output channel.
        tend_total=default_timer()
        self.epoch_forward_time=tend_total-tstart_total
        self.total_forward_time=self.total_forward_time+self.epoch_forward_time
        return x
    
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
    
    def get_grid_1d(self, shape, device):
        batchsize, basis, size_x = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)  # Shape: (x_size,).
        gridx = gridx.reshape(1, 1, size_x, 1).repeat([batchsize, basis, 1, 1])  # Shape: (batch, basis, x_size, 1).
        return gridx.to(device)
    
