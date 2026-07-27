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
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d_DFNO, self).__init__()

        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to retain; at most floor(N / 2) + 1.
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 1, dtype=torch.cfloat))  # Shape: (32, 32, 12, 1).
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 1, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes2, 1, dtype=torch.cfloat))  # Shape: (32, 32, 12, 1).
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes2, 1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):

        return torch.einsum("bicy,ioyj->bocy", input, weights)

    def forward(self, fx, fy):
        # fx shape: (batch, channels, terms, x_size).
        # fy shape: (batch, channels, terms, y_size).
        batchsize = fx.shape[0]
       
        # Compute Fourier coefficients along the last spatial axis.
        x_ft = torch.fft.rfft(fx,dim=-1)
        y_ft =torch.fft.rfft(fy,dim=-1)

        # Multiply the retained Fourier modes.
        outx_ft = torch.zeros(batchsize, self.out_channels,  fx.size(-2), fx.size(-1)//2+1, dtype=torch.cfloat, device=fx.device)
        outx_ft[:, :, :,:self.modes1] =  self.compl_mul1d(x_ft[:, :, :, :self.modes1], self.weights1)
        outx_ft[:, :, :,-self.modes1:] = self.compl_mul1d(x_ft[:, :, :,-self.modes1:], self.weights2)

        outy_ft = torch.zeros(batchsize, self.out_channels,  fy.size(-2), fy.size(-1)//2+1, dtype=torch.cfloat, device=fy.device)
        outy_ft[:, :, :,:self.modes2] =  self.compl_mul1d(y_ft[:, :, :,:self.modes2], self.weights3)
        outy_ft[:, :, :,-self.modes2:] = self.compl_mul1d(y_ft[:, :, :,-self.modes2:], self.weights4)

        # Return to physical space.
        fx = torch.fft.irfft(outx_ft, n=fx.size(-1))
        fy = torch.fft.irfft(outy_ft, n=fy.size(-1))

        return fx, fy


class Conv1d_DFNO(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(Conv1d_DFNO, self).__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        
        batch_size, C, P, length = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch_size * P, C, length)
        x = self.conv1d(x)
        x = x.view(batch_size, P, -1, length).permute(0, 2, 1, 3)
        return x
    

class FNO2d(nn.Module):
    def __init__(self, modes1, modes2,  width):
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

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width  # Channel width produced by the lifting layer.
        self.fc0 = nn.Linear(3, self.width)

        self.conv0 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d_DFNO(self.width, self.width, self.modes1, self.modes2)

        self.w0x = Conv1d_DFNO(self.width, self.width, 1)
        self.w0y = Conv1d_DFNO(self.width, self.width, 1)
        self.w1x = Conv1d_DFNO(self.width, self.width, 1)
        self.w1y = Conv1d_DFNO(self.width, self.width, 1)
        self.w2x = Conv1d_DFNO(self.width, self.width, 1)
        self.w2y = Conv1d_DFNO(self.width, self.width, 1)
        self.w3x = Conv1d_DFNO(self.width, self.width, 1)
        self.w3y = Conv1d_DFNO(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

        self.term = 25
        self.conv_to_H1 = nn.Conv2d(1, self.term, kernel_size=(1, 64))
        self.conv_to_1W = nn.Conv2d(1, self.term, kernel_size=(64, 1))

    

    def forward(self, x):

        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)  # Shape: (batch, x_size, y_size, channels).
        x = x.permute(0, 3, 1, 2)  # Shape: (batch, channels, x_size, y_size).
       
        Bd, Cd, Hd, Wd = x.shape
        x = x.reshape(Bd*Cd,1,Hd, Wd)
        fx = self.conv_to_H1(x)  # Shape: (batch * channels, terms, x_size, 1).
        fx = fx.reshape(Bd,Cd,-1,Hd)  # Shape: (batch, channels, terms, x_size).
        fy = self.conv_to_1W(x)  # Shape: (batch * channels, terms, 1, y_size).
        fy = fy.reshape(Bd,Cd,-1,Wd)  # Shape: (batch, channels, terms, y_size).
        
        fx1,fy1 = self.conv0(fx,fy)#fx1(50,32,3,64), fy1(50,32,3,64)
        fx2 = self.w0x(fx)#fx2(50,32,3,64)
        fy2 = self.w0y(fy)#fy2(50,32,3,64)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        
        fx1,fy1 = self.conv1(fx,fy)      
        fx2 = self.w1x(fx)
        fy2 = self.w1y(fy)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        
        fx1,fy1 = self.conv2(fx,fy)      
        fx2 = self.w2x(fx)
        fy2 = self.w2y(fy)
        fx = fx1 + fx2
        fy = fy1 + fy2
        fx = F.gelu(fx)
        fy = F.gelu(fy)
        
        fx1,fy1 = self.conv3(fx,fy)       
        fx2 = self.w3x(fx)#
        fy2 = self.w3y(fy)
        fx = fx1 + fx2
        fy = fy1 + fy2
        
        x=torch.einsum("bcki,bckj->bcij", fx, fy)
        
        x = x.permute(0, 2, 3, 1)  # Shape: (batch, x_size, y_size, channels).
        x = self.fc1(x)  # Shape: (batch, x_size, y_size, 128).
        x = F.gelu(x)
        x = self.fc2(x)  # Shape: (batch, x_size, y_size, 1).
        return x
    
    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]

        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])

        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)
    
    
