import torch
import numpy as np
from odl.contrib.torch import OperatorModule
import odl

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def ct_operator(image_size, n_angles, init='zero', dtype='float32'):

    if dtype == 'float64':
        torch_dtype = torch.float64
    else:
        torch_dtype = torch.float32
    # Define the space and geometry for the CT scan
    space = odl.uniform_discr([-image_size//2, -image_size//2], [image_size//2, image_size//2], [image_size, image_size], dtype=dtype, weighting=1.0)
    angle_partition = odl.uniform_partition(0, np.pi, n_angles)
    detector_size = int(np.ceil(np.sqrt(2)*image_size))
    detector_partition = odl.uniform_partition(-detector_size//2, detector_size//2, detector_size)
    geometry = odl.tomo.Parallel2dGeometry(angle_partition, detector_partition)

    T = odl.tomo.RayTransform(space, geometry)
    
    fbp = odl.tomo.fbp_op(T, filter_type='Hann', frequency_scaling=0.8)

    T_norm = T.norm(estimate=True)
    T = T / T_norm

    forward_operator = OperatorModule(T).to(device, dtype=torch_dtype)
    adjoint_operator = OperatorModule(T.adjoint).to(device, dtype=torch_dtype)
    A_dagger = OperatorModule(fbp).to(device, dtype=torch_dtype)

    def init_recon(x):
        if init=='pseudoinv':
            pinv = A_dagger(x)
            ## scale to 0-1
            pinv_max = torch.max(pinv)
            pinv_min = torch.min(pinv)
            res = (pinv - pinv_min) / (pinv_max - pinv_min)
            return res
        elif init=='zero':
            return 0*A_dagger(x)
        else:
            raise ValueError('Invalid init method')
    
    # Assume the operator norm is 1 after normalization
    operator_norm = 1.0
    
    W = odl.Gradient(space)
    W_adj = W.adjoint
    W = OperatorModule(W).to(device, dtype=torch_dtype)
    W_adj = OperatorModule(W_adj).to(device, dtype=torch_dtype)

    
    return forward_operator, adjoint_operator, operator_norm, init_recon, W, W_adj




