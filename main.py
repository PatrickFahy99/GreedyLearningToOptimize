import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.data import random_split
from learning_optimisation_functions import unsupervised_optimisation_validation, unsupervised_alternating_optimisation_validation, power_method_func
from utils import convolution_impl, convolution_adjoint_impl, convolution_pytorch
import torchvision
from operators import ct_operator
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'

train_name = 'CT'

if train_name not in ['blur', 'CT', 'WCRR_blur', 'WCRR_CT']:
    raise ValueError("Invalid training name. Choose from 'blur', 'CT', 'WCRR_blur', or 'WCRR_CT'.")


do_pointwise = False
do_convolution = True
do_scalar = True

## include heavy ball:
do_pointwise_mom = False
do_convolution_mom = True
do_scalar_mom = True

approx_min_iterations = 1001

pointwise_iters = 5000
kernel_iters = 5000
scalar_iters = 100

pointwise_mom_iters = 200
pointwise_outer_iters = 8

scalar_mom_iters = 50
scalar_outer_iters = 8

kernel_mom_iters = 1000
kernel_outer_iters = 5


### regularisation constants for learning parameters
reg1_const = 0
reg2_const = 0






def convolution(x, kernel):
    if kernel.shape[-1] < 15:
        return convolution_pytorch(x, kernel)
    else:
        return convolution_impl(x, kernel)


dtype = torch.float32
odl_dtype = 'float64' if dtype == torch.float64 else 'float32'

## number of functions in each set
N_TRAIN = 25
N_VAL = 100
N_CROSS_VAL = 100


noise_level = 0.01


if 'blur' in train_name:
    size = 5
    sigma = 1.5
    n = 96


    def gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
        """Creates a 2D Gaussian kernel."""
        x = torch.arange(size).float() - size // 2
        x = x.view(-1, 1)
        y = torch.arange(size).float() - size // 2
        y = y.view(1, -1)
        kernel_2d = torch.exp(-0.5 * (x**2 + y**2) / sigma**2)
        kernel_2d = kernel_2d / kernel_2d.sum()
        return kernel_2d.unsqueeze(0).unsqueeze(0)

    conv_kernel = gaussian_kernel(size, sigma).to(device, dtype=dtype)

    def forward_operator(x):
        return convolution(x, conv_kernel)

    adjoint_operator = forward_operator

    def init_recon(x):
        return x

    operator_norm = 1.0


    dataset = torchvision.datasets.STL10('datasets/STL10', split='test', transform=torchvision.transforms.ToTensor(), folds=1, download=True)
    try:
        train_dataset = torch.load(f'data/train_dataset_blur_{N_TRAIN}.pt')
        val_dataset = torch.load(f'data/val_dataset_blur_{N_VAL}.pt')
        cross_val_dataset = torch.load(f'data/cross_val_dataset_blur_{N_CROSS_VAL}.pt')
    except:
        dataset = torch.utils.data.Subset(dataset, list(range(N_TRAIN + N_VAL + N_CROSS_VAL)))
        train_dataset, val_dataset, cross_val_dataset = random_split(dataset, [N_TRAIN, N_VAL, N_CROSS_VAL])

        torch.save(train_dataset, f'data/train_dataset_blur_{N_TRAIN}.pt')
        torch.save(val_dataset, f'data/val_dataset_blur_{N_VAL}.pt')
        torch.save(cross_val_dataset, f'data/cross_val_dataset_blur_{N_CROSS_VAL}.pt')


if 'CT' in train_name:
    n_angles = 180
    n = 256

    forward_operator, adjoint_operator, operator_norm, init_recon, W, W_adj = ct_operator(n, n_angles, dtype=odl_dtype)

    dataset_name = f'data/SARS-COV-2_CT_non-COVID-{n}.pt'
    try:
        train_dataset = torch.load(f'data/train_dataset_CT_{n}_{N_TRAIN}.pt')
        val_dataset = torch.load(f'data/val_dataset_CT_{n}_{N_VAL}.pt')
        cross_val_dataset = torch.load(f'data/cross_val_dataset_CT_{n}_{N_CROSS_VAL}.pt')
    except:
        # Load and prepare the dataset
        dataset = torch.load(dataset_name).to(device, dtype=dtype)
        dataset = torch.utils.data.Subset(dataset, list(range(N_TRAIN + N_VAL + N_CROSS_VAL)))
        train_dataset, val_dataset, cross_val_dataset = random_split(dataset, [N_TRAIN, N_VAL, N_CROSS_VAL])
        torch.save(train_dataset, f'data/train_dataset_CT_{n}_{N_TRAIN}.pt')
        torch.save(val_dataset, f'data/val_dataset_CT_{n}_{N_VAL}.pt')
        torch.save(cross_val_dataset, f'data/cross_val_dataset_CT_{n}_{N_CROSS_VAL}.pt')

if train_name == 'blur':
    huber_const = 0.005
    reg_const = 2e-4

elif train_name == 'CT':
    huber_const = 0.01
    reg_const = 3e-4


def huber_grad(x, delta):
    return torch.where(torch.abs(x) < delta, x / delta, torch.sign(x))

def huber(x, delta):
    abs_x = torch.abs(x)
    loss = torch.where(abs_x < delta, 
                       0.5 * (x**2) / delta, 
                       abs_x - 0.5 * delta)
    return torch.sum(loss)


def reg_func(x):
    return (reg_const*huber(W(x), huber_const)) / x.shape[0]
    
def grad_reg_func(x):
    return reg_const*W_adj(huber_grad(W(x), huber_const))

def data_fit(x, y):
    return 0.5 * torch.norm(forward_operator(x) - y) ** 2 / x.shape[0]

def grad_data_fit(x, y):
    return adjoint_operator(forward_operator(x) - y)

def objective_function(x, y):
    return data_fit(x, y) + reg_func(x)

def grad_objective(x, y):
    return grad_data_fit(x, y) + grad_reg_func(x)


L_smooth_reg = 8 * reg_const / huber_const
L = operator_norm ** 2 + L_smooth_reg

print(f'f is L={L} smooth.')

one_over_L = 1 / L

L = [L] * N_TRAIN ## lipschitz constant for each function in the training dataset
L_max = L[0]

kernel_width = n
kernel_height = kernel_width

kernel_q_width = n ### the size of the kernel used for momentum
kernel_q_height = kernel_q_width


training_iterations = 400
mom_conv_training_iterations = 100
mom_scalar_training_iterations = 200


# Create data loaders for training and validation
data_loader = DataLoader(train_dataset, batch_size=N_TRAIN, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=N_VAL, shuffle=True)
cross_val_dataloader = DataLoader(cross_val_dataset, batch_size=N_CROSS_VAL, shuffle=True)


try:
    dict_pointwise_p = torch.load(f'Learned_Params/{train_name}/pointwise_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
    dict_pointwise_q = torch.load(f'Learned_Params/{train_name}/pointwise_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')
except:
    dict_pointwise_p = {}
    dict_pointwise_q = {}


try:
    dict_scalar_p = torch.load(f'Learned_Params/{train_name}/scalar_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
    dict_scalar_q = torch.load(f'Learned_Params/{train_name}/scalar_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')
except:
    dict_scalar_p = {}
    dict_scalar_q = {}


try:
    dict_kernel_p = torch.load(f'Learned_Params/{train_name}/kernel_dictionary_p_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')
    dict_kernel_q = torch.load(f'Learned_Params/{train_name}/kernel_dictionary_q_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')
except:
    dict_kernel_p = {}
    dict_kernel_q = {}


try:
    dict_pointwise = torch.load(f'Learned_Params/{train_name}/pointwise_dictionary_{noise_level}_{reg1_const}.pt')
except:
    dict_pointwise = {}

try:
    dict_scalar = torch.load(f'Learned_Params/{train_name}/scalar_dictionary_{noise_level}_{reg1_const}.pt')
except:
    dict_scalar = {}

try:
    dict_kernel = torch.load(f'Learned_Params/{train_name}/kernel_dictionary_{noise_level}_{kernel_width}_{reg1_const}.pt')
except:
    dict_kernel = {}



start_plot_view = len(dict_kernel)
show_every = 10


def Bkt_vanilla(x, op=lambda x,y:x*y):
    def func(theta):
        return op(x, theta)
    return func

def B_scalar_adjoint(w):
    def func(theta):
        return torch.sum(w * theta, dim=(1, 2, 3))
    return func


def B_kernel_adjoint(w, kernel_length):
    def func(theta):
        return convolution_adjoint_impl(w, theta, output_length=kernel_length)#convolution_adjoint_impl(w, theta)
    return func



if __name__ == '__main__':

    ### getting test data observations
    try:

        xs_val = torch.load(f'ApproxRecon/val_dataset_{train_name}_{n}_{noise_level}_{N_VAL}.pt').to(device, dtype=dtype)
        noisy_observations1_val = torch.load(f'ApproxRecon/noisy_observations_val_{train_name}_{n}_{noise_level}_{N_VAL}.pt').to(device, dtype=dtype)

    except:

        for i, data in enumerate(val_dataloader):
            # Preprocess the images
            if 'blur' in train_name:
                xs_val, label = data
            else:
                xs_val = data
            xs_val = xs_val.mean(dim=1, keepdim=True).to(device, dtype=dtype)
            #xs_val = F.interpolate(xs_val, size=(n, n), mode='bilinear', align_corners=False)

            clean_observations_val = forward_operator(xs_val)
            noisy_observations1_val = clean_observations_val + (noise_level * torch.randn_like(clean_observations_val) * torch.mean(torch.abs(clean_observations_val).view(xs_val.shape[0], -1), dim=1).unsqueeze(1).unsqueeze(1).unsqueeze(1))
            
            torch.save(xs_val, f'ApproxRecon/val_dataset_{train_name}_{n}_{noise_level}_{N_VAL}.pt')
            torch.save(noisy_observations1_val, f'ApproxRecon/noisy_observations_val_{train_name}_{n}_{noise_level}_{N_VAL}.pt')
            print('saved val dataset')

    ## x0
    inpt_val = init_recon(noisy_observations1_val)


    # Initialize objective values for different methods
    obj_val_pointwise = [objective_function(inpt_val, noisy_observations1_val).item()] ### with momentum
    obj_val_convolution = [objective_function(inpt_val, noisy_observations1_val).item()]
    obj_val_scalar = [objective_function(inpt_val, noisy_observations1_val).item()]
    obj_val_pointwise_orig = [objective_function(inpt_val, noisy_observations1_val).item()] ### without momentum
    obj_val_convolution_orig = [objective_function(inpt_val, noisy_observations1_val).item()]
    obj_val_scalar_orig = [objective_function(inpt_val, noisy_observations1_val).item()]

    # Clone initial reconstruction for different methods
    inpt_val_pointwise = inpt_val.clone()
    inpt_val_convolution = inpt_val.clone()
    inpt_val_scalar = inpt_val.clone()

    inpt_val_pointwise_orig = inpt_val.clone()
    inpt_val_convolution_orig = inpt_val.clone()
    inpt_val_scalar_orig = inpt_val.clone()

    inpt_val_pointwise_m1 = inpt_val.clone()
    inpt_val_convolution_m1 = inpt_val.clone()
    inpt_val_scalar_m1 = inpt_val.clone()    



    ### calculate an approximate minimum for the functions.
    ### NOTE: this is not required, it is just used for improved visualisation of the learned performance.
    try:
        inpt_val_agd = torch.load(f'ApproxRecon/final_reconstruction_{train_name}_val_{n}_{noise_level}_{N_VAL}_cross_val.pt').to(device, dtype=dtype)
        approx_min_val = torch.load(f'ApproxRecon/{train_name}_val_{n}_{noise_level}_{N_VAL}_approx_min_cross_val.pt')
        obj_val_agd = torch.load(f'ApproxRecon/{train_name}_val_{n}_{noise_level}_{N_VAL}_obj_cross_val.pt')

    except:
        obj_val_agd = [objective_function(inpt_val, noisy_observations1_val).item()]
        inpt_val_agd = inpt_val.clone()
        inpt_val_agd_m1 = inpt_val.clone()

        tnew = 1
        for k in tqdm(range(approx_min_iterations)):

            tnew, told = (1 + np.sqrt(1 + 4 * tnew ** 2)) / 2, tnew
            alphat = (told - 1) / tnew
            yk_val = inpt_val_agd + alphat * (inpt_val_agd - inpt_val_agd_m1)
            grad_val_agd = grad_objective(yk_val, noisy_observations1_val)
            inpt_val_agd, inpt_val_agd_m1 = yk_val - one_over_L * grad_val_agd, inpt_val_agd
            obj_val_agd.append(objective_function(inpt_val_agd, noisy_observations1_val).item())

            if k % 100 == 0:
                approx_min_val = min(obj_val_agd) 
                iterations = np.arange(0, len(obj_val_agd))
                marker_every = 10
                plt.figure(figsize=(10, 8), dpi=300)
                plt.semilogy(iterations, (-approx_min_val + np.array(obj_val_agd)), label='Accelerated Gradient Descent', linestyle='-.', marker='x', color='yellow')
                plt.xlabel('Iteration $k$', fontsize=14)
                plt.ylabel(f'$f(x^k) - f(x^*)$ Averaged Over Dataset of size {N_TRAIN}', fontsize=14)
                plt.title(f'Test Convergence Plots for {train_name}', fontsize=16)
                plt.legend(fontsize=12, loc='upper right')
                plt.grid(True, which="both", linestyle='--', linewidth=0.5)
                plt.tight_layout()
                plt.show()

        x_val_star = inpt_val_agd.clone()
        
        approx_min_val = min(obj_val_agd) 

        torch.save(x_val_star, f'ApproxRecon/final_reconstruction_{train_name}_val_{n}_{noise_level}_{N_VAL}_cross_val.pt')
        torch.save(approx_min_val, f'ApproxRecon/{train_name}_val_{n}_{noise_level}_{N_VAL}_approx_min_cross_val.pt')
        torch.save(obj_val_agd, f'ApproxRecon/{train_name}_val_{n}_{noise_level}_{N_VAL}_obj_cross_val.pt')


    x_val_star = inpt_val_agd.clone()





    ### data used for early stopping - NOTE: not included in preprint
    try:
        xs_cross_val = torch.load(f'ApproxRecon/cross_val_dataset_{train_name}_{n}_{noise_level}_{N_CROSS_VAL}.pt').to(device, dtype=dtype)
        noisy_observations1_cross_val = torch.load(f'ApproxRecon/noisy_observations_cross_val_{train_name}_{n}_{noise_level}_{N_CROSS_VAL}.pt').to(device, dtype=dtype)

    except:

        for i, data in enumerate(cross_val_dataloader):
            # Preprocess the images
            if 'blur' in train_name:
                xs_cross_val, label = data
            else:
                xs_cross_val = data
            xs_cross_val = xs_cross_val.mean(dim=1, keepdim=True).to(device, dtype=dtype)
            #xs_cross_val = F.interpolate(xs_cross_val, size=(n, n), mode='bilinear', align_corners=False)

            # Create clean and noisy observations
            clean_observations_cross_val = forward_operator(xs_cross_val)
            noisy_observations1_cross_val = clean_observations_cross_val + (noise_level * torch.randn_like(clean_observations_cross_val) * torch.mean(torch.abs(clean_observations_cross_val).view(xs_cross_val.shape[0], -1), dim=1).unsqueeze(1).unsqueeze(1).unsqueeze(1))

            torch.save(xs_cross_val, f'ApproxRecon/cross_val_dataset_{train_name}_{n}_{noise_level}_{N_CROSS_VAL}.pt')
            torch.save(noisy_observations1_cross_val, f'ApproxRecon/noisy_observations_cross_val_{train_name}_{n}_{noise_level}_{N_CROSS_VAL}.pt')
            print('saved cross val dataset')

    xs_cross_val = xs_cross_val.to(device, dtype=dtype)
    noisy_observations1_cross_val = noisy_observations1_cross_val.to(device, dtype=dtype)

    inpt_cross_val = init_recon(noisy_observations1_cross_val)
    # Initialize objective values for different methods
    obj_cross_val_pointwise = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
    obj_cross_val_convolution = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
    obj_cross_val_scalar = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
    obj_cross_val_pointwise_orig = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
    obj_cross_val_convolution_orig = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
    obj_cross_val_scalar_orig = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]

    # Clone initial reconstruction for different methods
    inpt_cross_val_pointwise = inpt_cross_val.clone()
    inpt_cross_val_convolution = inpt_cross_val.clone()
    inpt_cross_val_scalar = inpt_cross_val.clone()
    
    inpt_cross_val_pointwise_orig = inpt_cross_val.clone()
    inpt_cross_val_convolution_orig = inpt_cross_val.clone()
    inpt_cross_val_scalar_orig = inpt_cross_val.clone()

    inpt_cross_val_pointwise_m1 = inpt_cross_val.clone()
    inpt_cross_val_convolution_m1 = inpt_cross_val.clone()
    inpt_cross_val_scalar_m1 = inpt_cross_val.clone()    


    try:
        inpt_cross_val_agd = torch.load(f'ApproxRecon/final_reconstruction_{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}.pt').to(device, dtype=dtype)
        approx_min_cross_val = torch.load(f'ApproxRecon/{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}_approx_min.pt')
        obj_cross_val_agd = torch.load(f'ApproxRecon/{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}_obj.pt')

    except:

        tnew = 1
        
        obj_cross_val_agd = [objective_function(inpt_cross_val, noisy_observations1_cross_val).item()]
        inpt_cross_val_agd = inpt_cross_val.clone()
        inpt_cross_val_agd_m1 = inpt_cross_val.clone()

        for k in tqdm(range(approx_min_iterations)):

            tnew, told = (1 + np.sqrt(1 + 4 * tnew ** 2)) / 2, tnew
            alphat = (told - 1) / tnew
            yk_cross_val = inpt_cross_val_agd + alphat * (inpt_cross_val_agd - inpt_cross_val_agd_m1)
            grad_cross_val_agd = grad_objective(yk_cross_val, noisy_observations1_cross_val)
            inpt_cross_val_agd, inpt_cross_val_agd_m1 = yk_cross_val - one_over_L * grad_cross_val_agd, inpt_cross_val_agd
            obj_cross_val_agd.append(objective_function(inpt_cross_val_agd, noisy_observations1_cross_val).item())

            if k % 100 == 0:
                approx_min_cross_val = min(obj_cross_val_agd) 
                iterations = np.arange(0, len(obj_cross_val_agd))
                marker_every = 10
                plt.figure(figsize=(10, 8), dpi=300)
                plt.semilogy(iterations, (-approx_min_cross_val + np.array(obj_cross_val_agd)), label='Accelerated Gradient Descent', linestyle='-.', marker='x', color='yellow')
                plt.xlabel('Iteration $k$', fontsize=14)
                plt.ylabel(f'$f(x^k) - f(x^*)$ Averaged Over Dataset of size {N_CROSS_VAL}', fontsize=14)
                plt.title(f'CROSS Test Convergence Plots for {train_name}', fontsize=16)
                plt.legend(fontsize=12, loc='upper right')
                plt.grid(True, which="both", linestyle='--', linewidth=0.5)
                plt.tight_layout()
                plt.show()

        x_cross_val_star = inpt_cross_val_agd.clone()
        
        approx_min_cross_val = min(obj_cross_val_agd) 

        torch.save(x_cross_val_star, f'ApproxRecon/final_reconstruction_{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}.pt')
        torch.save(approx_min_cross_val, f'ApproxRecon/{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}_approx_min.pt')
        torch.save(obj_cross_val_agd, f'ApproxRecon/{train_name}_cross_val_{n}_{noise_level}_{N_CROSS_VAL}_obj.pt')



    x_cross_val_star = inpt_cross_val_agd.clone()



    try:
        xs = torch.load(f'ApproxRecon/train_dataset_{train_name}_{n}_{noise_level}_{N_TRAIN}_cross_val.pt').to(device, dtype=dtype)
        noisy_observations1 = torch.load(f'ApproxRecon/noisy_observations_{train_name}_{n}_{noise_level}_{N_TRAIN}_cross_val.pt').to(device, dtype=dtype)
    
    except:


        for i, data in enumerate(data_loader):
            # Preprocess the images
            if 'blur' in train_name:
                xs, label = data
            else:
                xs = data
            xs = xs.mean(dim=1, keepdim=True).to(device, dtype=dtype)
            #xs = F.interpolate(xs, size=(n, n), mode='bilinear', align_corners=False)
            
            # Create clean and noisy observations
            clean_observations = forward_operator(xs)
            noisy_observations1 = clean_observations + (noise_level * torch.randn_like(clean_observations) * torch.mean(torch.abs(clean_observations).view(xs.shape[0], -1), dim=1).unsqueeze(1).unsqueeze(1).unsqueeze(1))
            
        
            torch.save(xs, f'ApproxRecon/train_dataset_{train_name}_{n}_{noise_level}_{N_TRAIN}_cross_val.pt')
            torch.save(noisy_observations1, f'ApproxRecon/noisy_observations_{train_name}_{n}_{noise_level}_{N_TRAIN}_cross_val.pt')
            print('saved dataset')

    # Initial reconstruction from noisy observations
    inpt = init_recon(noisy_observations1)

    # Initialize objective values for different methods
    obj_pointwise = [objective_function(inpt, noisy_observations1).item()]
    obj_convolution = [objective_function(inpt, noisy_observations1).item()]
    obj_scalar = [objective_function(inpt, noisy_observations1).item()]
    obj_pointwise_orig = [objective_function(inpt, noisy_observations1).item()]
    obj_convolution_orig = [objective_function(inpt, noisy_observations1).item()]
    obj_scalar_orig = [objective_function(inpt, noisy_observations1).item()]


    # Clone initial reconstruction for different methods
    inpt_pointwise = inpt.clone()
    inpt_convolution = inpt.clone()
    inpt_scalar = inpt.clone()

    inpt_pointwise_orig = inpt.clone()
    inpt_convolution_orig = inpt.clone()
    inpt_scalar_orig = inpt.clone()

    inpt_pointwise_m1 = inpt.clone()
    inpt_convolution_m1 = inpt.clone()
    inpt_scalar_m1 = inpt.clone()
    # Accelerated Gradient Descent (AGD) method
    try:
        obj_agd = torch.load(f'ApproxRecon/obj_agd_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt')
        approx_min = torch.load(f'ApproxRecon/approx_min_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt')
        x_star = torch.load(f'ApproxRecon/x_star_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt').to(device, dtype=dtype)

    except:
        tnew = 1
        
        obj_agd = [objective_function(inpt, noisy_observations1).item()]
        inpt_agd = inpt.clone()
        inpt_agd_m1 = inpt.clone()

        for k in tqdm(range(approx_min_iterations)):

            tnew, told = (1 + np.sqrt(1 + 4 * tnew ** 2)) / 2, tnew
            alphat = (told - 1) / tnew
            yk = inpt_agd + alphat * (inpt_agd - inpt_agd_m1)
            grad_agd = grad_objective(yk, noisy_observations1)
            inpt_agd, inpt_agd_m1 = yk - one_over_L * grad_agd, inpt_agd
            obj_agd.append(objective_function(inpt_agd, noisy_observations1).item())

        x_star = inpt_agd.clone()

        approx_min = min(obj_agd) 

        torch.save(x_star, f'ApproxRecon/x_star_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt')
        torch.save(approx_min, f'ApproxRecon/approx_min_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt')
        torch.save(obj_agd, f'ApproxRecon/obj_agd_{train_name}_{n}_{noise_level}_{N_TRAIN}.pt')


    # Plot convergence of AGD
    iterations = np.arange(0, len(obj_agd))
    marker_every = 10
    plt.figure(figsize=(10, 8), dpi=300)
    plt.loglog(1+iterations, (-approx_min + np.array(obj_agd)), label='Accelerated Gradient Descent', linestyle='-.', marker='x', color='yellow')
    #plt.loglog(1+np.arange(0, len(obj_conv_orig)), (-approx_min + np.array(obj_conv_orig)), label='Convolution No Momentum', linestyle='-.', marker='x', color='green')
    plt.xlabel('Iteration $k$', fontsize=14)
    plt.ylabel(f'$f(x^k) - f(x^*)$ Averaged Over Dataset of size {N_TRAIN}', fontsize=14)
    plt.title(f'Training Convergence Plots for {train_name}', fontsize=16)
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.show()


    # Main training loop for preconditioning methods
    for k in tqdm(range(training_iterations)):
        grad_pointwise = grad_objective(inpt_pointwise, noisy_observations1)
        grad_convolution = grad_objective(inpt_convolution, noisy_observations1)
        grad_scalar = grad_objective(inpt_scalar, noisy_observations1)

        grad_pointwise_orig = grad_objective(inpt_pointwise_orig, noisy_observations1)
        grad_convolution_orig = grad_objective(inpt_convolution_orig, noisy_observations1)
        grad_scalar_orig = grad_objective(inpt_scalar_orig, noisy_observations1)

        diff_pointwise = inpt_pointwise_m1 - inpt_pointwise
        diff_scalar = inpt_scalar_m1 - inpt_scalar
        diff_convolution = inpt_convolution_m1 - inpt_convolution


        grad_cross_val_pointwise = grad_objective(inpt_cross_val_pointwise, noisy_observations1_cross_val)
        grad_cross_val_convolution = grad_objective(inpt_cross_val_convolution, noisy_observations1_cross_val)
        grad_cross_val_scalar = grad_objective(inpt_cross_val_scalar, noisy_observations1_cross_val)
        grad_cross_val_pointwise_orig = grad_objective(inpt_cross_val_pointwise_orig, noisy_observations1_cross_val)
        grad_cross_val_scalar_orig = grad_objective(inpt_cross_val_scalar_orig, noisy_observations1_cross_val)
        grad_cross_val_convolution_orig = grad_objective(inpt_cross_val_convolution_orig, noisy_observations1_cross_val)

        diff_cross_val_pointwise = inpt_cross_val_pointwise_m1 - inpt_cross_val_pointwise
        diff_cross_val_scalar = inpt_cross_val_scalar_m1 - inpt_cross_val_scalar
        diff_cross_val_convolution = inpt_cross_val_convolution_m1 - inpt_cross_val_convolution


        grad_val_pointwise = grad_objective(inpt_val_pointwise, noisy_observations1_val)
        grad_val_convolution = grad_objective(inpt_val_convolution, noisy_observations1_val)
        grad_val_scalar = grad_objective(inpt_val_scalar, noisy_observations1_val)

        grad_val_pointwise_orig = grad_objective(inpt_val_pointwise_orig, noisy_observations1_val)
        grad_val_convolution_orig = grad_objective(inpt_val_convolution_orig, noisy_observations1_val)
        grad_val_scalar_orig = grad_objective(inpt_val_scalar_orig, noisy_observations1_val)

        diff_val_pointwise = inpt_val_pointwise_m1 - inpt_val_pointwise
        diff_val_scalar = inpt_val_scalar_m1 - inpt_val_scalar
        diff_val_convolution = inpt_val_convolution_m1 - inpt_val_convolution


        if do_pointwise:

            try:
                pointwise_preconditioner_orig = dict_pointwise[k]

            except:
                print('POINTWISE ORIG')
                pointwise_preconditioner_orig = (1 / L_max) * torch.ones((1, 1, n, n)).to(device, dtype=dtype)

                Bkt_pointwise = Bkt_vanilla(grad_pointwise_orig)
                Bkt_adj_pointwise = Bkt_vanilla(grad_pointwise_orig)
                Bkt_pointwise_list = [Bkt_vanilla(grad_pointwise_orig[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                Bkt_adj_pointwise_list = [Bkt_vanilla(grad_pointwise_orig[i].unsqueeze(0)) for i in range(inpt.shape[0])]

                Bkt_pointwise_cross_val = Bkt_vanilla(grad_pointwise_orig)

                p_tilde = pointwise_preconditioner_orig.clone()

                pointwise_preconditioner_orig = unsupervised_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), inpt_pointwise_orig, inpt_pointwise_orig, pointwise_preconditioner_orig, L, approx_min, approx_min, Bkt_pointwise, Bkt_adj_pointwise, Bkt_pointwise_list, Bkt_adj_pointwise_list, Bkt_pointwise_cross_val, max_iter=pointwise_iters, lmbda=reg1_const, p_tilde=p_tilde)

                dict_pointwise[k] = pointwise_preconditioner_orig

                torch.save(dict_pointwise, f'Learned_Params/{train_name}/pointwise_dictionary_{noise_level}_{reg1_const}.pt')
            
        if do_scalar:     

            try:
                scalar_step_orig = dict_scalar[k]
            except:
                print('SCALAR ORIG')
                scalar_step_orig = (1 / L_max) * torch.ones((1, 1, 1, 1)).to(device, dtype=dtype)

                Bkt_scalar = Bkt_vanilla(grad_scalar_orig)
                Bkt_adj_scalar = B_scalar_adjoint(grad_scalar_orig)
                Bkt_scalar_list = [Bkt_vanilla(grad_scalar_orig[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                Bkt_adj_scalar_list = [B_scalar_adjoint(grad_scalar_orig[i].unsqueeze(0)) for i in range(inpt.shape[0])]

                Bkt_scalar_cross_val = Bkt_vanilla(grad_cross_val_scalar_orig)

                p_tilde = scalar_step_orig.clone()

                scalar_step_orig = unsupervised_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1_cross_val), lambda x: grad_objective(x, noisy_observations1_cross_val), inpt_scalar_orig, inpt_cross_val_scalar_orig, scalar_step_orig, L, approx_min, approx_min_cross_val, Bkt_scalar, Bkt_adj_scalar, Bkt_scalar_list, Bkt_adj_scalar_list, Bkt_scalar_cross_val, max_iter=scalar_iters, lmbda=reg1_const, p_tilde=p_tilde)

                dict_scalar[k] = scalar_step_orig

                torch.save(dict_scalar, f'Learned_Params/{train_name}/scalar_dictionary_{noise_level}_{reg1_const}.pt')

                scalar_step_orig = torch.tensor([scalar_step_orig]).to(device, dtype=dtype)
            
        
        if do_convolution:

            try:
                kernel_orig = dict_kernel[k]

            except:
                print('KERNEL ORIG')
                kernel_orig = torch.zeros((1, 1, kernel_width, kernel_height)).to(device, dtype=dtype)
                kernel_orig[0, 0, kernel_width // 2, kernel_height // 2] = 1 / L_max
                


                p_tilde = kernel_orig.clone()

                Bkt_kernel = Bkt_vanilla(grad_convolution_orig, op=lambda x,y:convolution(x, y))
                Bkt_adj_kernel = B_kernel_adjoint(grad_convolution_orig, kernel_width)
                Bkt_kernel_list = [Bkt_vanilla(grad_convolution_orig[i].unsqueeze(0), op=lambda x,y:convolution(x, y)) for i in range(inpt.shape[0])]
                Bkt_adj_kernel_list = [B_kernel_adjoint(grad_convolution_orig[i].unsqueeze(0), kernel_width) for i in range(inpt.shape[0])]
                
                Bkt_kernel_cross_val = Bkt_vanilla(grad_cross_val_convolution_orig, op=lambda x,y:convolution(x, y))

                kernel_orig = unsupervised_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1_cross_val), lambda x: grad_objective(x, noisy_observations1_cross_val), inpt_convolution_orig, inpt_cross_val_convolution_orig, kernel_orig, L, approx_min, approx_min_cross_val, Bkt_kernel, Bkt_adj_kernel, Bkt_kernel_list, Bkt_adj_kernel_list, Bkt_kernel_cross_val, max_iter=kernel_iters, lmbda=reg1_const, p_tilde=p_tilde)

                dict_kernel[k] = kernel_orig
                torch.save(dict_kernel, f'Learned_Params/{train_name}/kernel_dictionary_{noise_level}_{kernel_width}_{reg1_const}.pt')


        
        if do_pointwise_mom:
            try:
                pointwise_preconditioner_p = dict_pointwise_p[k]
                pointwise_preconditioner_q = dict_pointwise_q[k]
            
            except:

                if k == 0:

                    pointwise_preconditioner_q = torch.zeros((1, 1, n, n)).to(device, dtype=dtype)
                    
                    pointwise_preconditioner_p = pointwise_preconditioner_orig

                    dict_pointwise_p[k] = pointwise_preconditioner_p
                    dict_pointwise_q[k] = pointwise_preconditioner_q

                    torch.save(dict_pointwise_p, f'Learned_Params/{train_name}/pointwise_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
                    torch.save(dict_pointwise_q, f'Learned_Params/{train_name}/pointwise_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')

                    do_pointwise_mom = True

                else:

                    pointwise_preconditioner_q = torch.zeros((1, 1, n, n)).to(device, dtype=dtype)
                    pointwise_preconditioner_p = one_over_L*torch.ones((1, 1, n, n)).to(device, dtype=dtype)

                    print('POINTWISE')
                    Bkt_pointwise_p = Bkt_vanilla(grad_pointwise)
                    Bkt_adj_pointwise_p = Bkt_vanilla(grad_pointwise)
                    Bkt_pointwise_list_p = [Bkt_vanilla(grad_pointwise[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    Bkt_adj_pointwise_list_p = [Bkt_vanilla(grad_pointwise[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    
                    Bkt_pointwise_q = Bkt_vanilla(diff_pointwise)
                    Bkt_adj_pointwise_q = Bkt_vanilla(diff_pointwise)
                    Bkt_pointwise_list_q = [Bkt_vanilla(diff_pointwise[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    Bkt_adj_pointwise_list_q = [Bkt_vanilla(diff_pointwise[i].unsqueeze(0)) for i in range(inpt.shape[0])]

                    p_tilde = pointwise_preconditioner_p.clone()
                    q_tilde = pointwise_preconditioner_q.clone()

                    Bkt_1_cross_val = Bkt_vanilla(grad_pointwise)
                    Bkt_2_cross_val = Bkt_vanilla(diff_pointwise)
                    
                    pointwise_preconditioner_p, pointwise_preconditioner_q = unsupervised_alternating_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), inpt_pointwise, inpt_pointwise, pointwise_preconditioner_p, pointwise_preconditioner_q, L, approx_min, approx_min, Bkt_pointwise_p, Bkt_adj_pointwise_p, Bkt_pointwise_list_p, Bkt_adj_pointwise_list_p, Bkt_pointwise_q, Bkt_adj_pointwise_q, Bkt_pointwise_list_q, Bkt_adj_pointwise_list_q, Bkt_1_cross_val, Bkt_2_cross_val, max_iter=pointwise_mom_iters, outer_iterations=pointwise_outer_iters, reg1=reg1_const, reg2=reg2_const, p_tilde=p_tilde, q_tilde=q_tilde)
                    
                    dict_pointwise_p[k] = pointwise_preconditioner_p
                    dict_pointwise_q[k] = pointwise_preconditioner_q

                    torch.save(dict_pointwise_p, f'Learned_Params/{train_name}/pointwise_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
                    torch.save(dict_pointwise_q, f'Learned_Params/{train_name}/pointwise_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')

        if do_scalar_mom:
            try:
                scalar_step = dict_scalar_p[k]
                beta_step = dict_scalar_q[k]

                if not isinstance(scalar_step, torch.Tensor):
                    scalar_step = torch.tensor([scalar_step]).to(device, dtype=dtype)
                if not isinstance(beta_step, torch.Tensor):
                    beta_step = torch.tensor([beta_step]).to(device, dtype=dtype)
            
            except:
                if k == 0:
            
                    scalar_step = scalar_step_orig.to(device, dtype=dtype)
                    beta_step = torch.zeros(1, 1, 1, 1).to(device, dtype=dtype)
                    dict_scalar_p[k] = scalar_step
                    dict_scalar_q[k] = beta_step

                    torch.save(dict_scalar_p, f'Learned_Params/{train_name}/scalar_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
                    torch.save(dict_scalar_q, f'Learned_Params/{train_name}/scalar_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')

                else:

                    scalar_step = one_over_L*torch.ones(1, 1, 1, 1).to(device, dtype=dtype)
                    beta_step = torch.zeros(1, 1, 1, 1).to(device, dtype=dtype)

                    print('SCALAR')
                    Bkt_scalar_p = Bkt_vanilla(grad_scalar)
                    Bkt_adj_scalar_p = B_scalar_adjoint(grad_scalar)
                    Bkt_scalar_list_p = [Bkt_vanilla(grad_scalar[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    Bkt_adj_scalar_list_p = [B_scalar_adjoint(grad_scalar[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    
                    Bkt_scalar_q = Bkt_vanilla(diff_scalar)
                    Bkt_adj_scalar_q = B_scalar_adjoint(diff_scalar)
                    Bkt_scalar_list_q = [Bkt_vanilla(diff_scalar[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    Bkt_adj_scalar_list_q = [B_scalar_adjoint(diff_scalar[i].unsqueeze(0)) for i in range(inpt.shape[0])]
                    p_tilde = scalar_step.clone()
                    q_tilde = beta_step.clone()
                    Bkt_1_cross_val = Bkt_vanilla(grad_cross_val_scalar)
                    Bkt_2_cross_val = Bkt_vanilla(diff_cross_val_scalar)
                    
                    scalar_step, beta_step = unsupervised_alternating_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1_cross_val), lambda x: grad_objective(x, noisy_observations1_cross_val), inpt_scalar, inpt_cross_val_scalar, scalar_step, beta_step, L, approx_min, approx_min_cross_val, Bkt_scalar_p, Bkt_adj_scalar_p, Bkt_scalar_list_p, Bkt_adj_scalar_list_p, Bkt_scalar_q, Bkt_adj_scalar_q, Bkt_scalar_list_q, Bkt_adj_scalar_list_q, Bkt_1_cross_val, Bkt_2_cross_val, max_iter=scalar_mom_iters, outer_iterations=scalar_outer_iters, reg1=reg1_const, reg2=reg2_const, p_tilde=p_tilde, q_tilde=q_tilde)
                    
                    dict_scalar_p[k] = torch.mean(scalar_step).item()
                    dict_scalar_q[k] = torch.mean(beta_step).item()

                    torch.save(dict_scalar_p, f'Learned_Params/{train_name}/scalar_dictionary_p_{noise_level}_{reg1_const}_{reg2_const}.pt')
                    torch.save(dict_scalar_q, f'Learned_Params/{train_name}/scalar_dictionary_q_{noise_level}_{reg1_const}_{reg2_const}.pt')
                        


        if do_convolution_mom:
            try:

                kernel_p = dict_kernel_p[k]
                kernel_q = dict_kernel_q[k]

            except:

                if k == 0:
                    kernel_p = dict_kernel[0]
                    kernel_q = torch.zeros((1, 1, kernel_q_width, kernel_q_height)).to(device, dtype=dtype)
                    dict_kernel_p[k] = kernel_p
                    dict_kernel_q[k] = kernel_q

                    torch.save(dict_kernel_p, f'Learned_Params/{train_name}/kernel_dictionary_p_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')
                    torch.save(dict_kernel_q, f'Learned_Params/{train_name}/kernel_dictionary_q_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')

                else:

                    if k < mom_conv_training_iterations:
                        print('KERNEL MOMENTUM')

                        Bkt_kernel_p = Bkt_vanilla(grad_convolution, op=lambda x,y:convolution(x, y))
                        Bkt_adj_kernel_p = B_kernel_adjoint(grad_convolution, kernel_width)
                        Bkt_kernel_list_p = [Bkt_vanilla(grad_convolution[i].unsqueeze(0), op=lambda x,y:convolution(x, y)) for i in range(inpt.shape[0])]
                        Bkt_adj_kernel_list_p = [B_kernel_adjoint(grad_convolution[i].unsqueeze(0), kernel_width) for i in range(inpt.shape[0])]
                    
                        Bkt_kernel_q = Bkt_vanilla(diff_convolution, op=lambda x,y:convolution(x, y))
                        Bkt_adj_kernel_q = B_kernel_adjoint(diff_convolution, kernel_q_width)
                        Bkt_kernel_list_q = [Bkt_vanilla(diff_convolution[i].unsqueeze(0), op=lambda x,y:convolution(x, y)) for i in range(inpt.shape[0])]
                        Bkt_adj_kernel_list_q = [B_kernel_adjoint(diff_convolution[i].unsqueeze(0), kernel_q_width) for i in range(inpt.shape[0])]
                        
                        p_tilde = kernel_p.clone()
                        q_tilde = kernel_q.clone()

                        Bkt_1_cross_val = Bkt_vanilla(grad_cross_val_convolution, op=lambda x,y:convolution(x, y))
                        Bkt_2_cross_val = Bkt_vanilla(diff_cross_val_convolution, op=lambda x,y:convolution(x, y))
                        
                        kernel_p, kernel_q = unsupervised_alternating_optimisation_validation(lambda x: objective_function(x, noisy_observations1), lambda x: grad_objective(x, noisy_observations1), lambda x: objective_function(x, noisy_observations1_cross_val), lambda x: grad_objective(x, noisy_observations1_cross_val), inpt_convolution, inpt_cross_val_convolution, kernel_p, kernel_q, L, approx_min, approx_min_cross_val, Bkt_kernel_p, Bkt_adj_kernel_p, Bkt_kernel_list_p, Bkt_adj_kernel_list_p, Bkt_kernel_q, Bkt_adj_kernel_q, Bkt_kernel_list_q, Bkt_adj_kernel_list_q, Bkt_1_cross_val, Bkt_2_cross_val, max_iter=kernel_mom_iters, outer_iterations=kernel_outer_iters, alternating=False, manual=True, reg1=reg1_const, reg2=reg2_const, p_tilde=p_tilde, q_tilde=q_tilde)

                    
                        dict_kernel_p[k] = kernel_p
                        dict_kernel_q[k] = kernel_q

                        torch.save(dict_kernel_p, f'Learned_Params/{train_name}/kernel_dictionary_p_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')
                        torch.save(dict_kernel_q, f'Learned_Params/{train_name}/kernel_dictionary_q_{noise_level}_{kernel_width}_{kernel_q_width}_{reg1_const}_{reg2_const}.pt')



        if do_pointwise:
            inpt_cross_val_pointwise_orig = inpt_cross_val_pointwise_orig - pointwise_preconditioner_orig * grad_cross_val_pointwise_orig
            inpt_pointwise_orig = inpt_pointwise_orig - pointwise_preconditioner_orig * grad_pointwise_orig
            inpt_val_pointwise_orig = inpt_val_pointwise_orig - pointwise_preconditioner_orig * grad_val_pointwise_orig
            obj_pointwise_orig.append(objective_function(inpt_pointwise_orig, noisy_observations1).item())
            obj_val_pointwise_orig.append(objective_function(inpt_val_pointwise_orig, noisy_observations1_val).item())

        if do_scalar:
            inpt_cross_val_scalar_orig = inpt_cross_val_scalar_orig - scalar_step_orig * grad_cross_val_scalar_orig
            inpt_scalar_orig = inpt_scalar_orig - scalar_step_orig * grad_scalar_orig
            inpt_val_scalar_orig = inpt_val_scalar_orig - scalar_step_orig * grad_val_scalar_orig
            obj_scalar_orig.append(objective_function(inpt_scalar_orig, noisy_observations1).item())
            obj_val_scalar_orig.append(objective_function(inpt_val_scalar_orig, noisy_observations1_val).item())
        
        if do_convolution:
            inpt_cross_val_convolution_orig = inpt_cross_val_convolution_orig - convolution(grad_cross_val_convolution_orig, kernel_orig)
            inpt_convolution_orig = inpt_convolution_orig - convolution(grad_convolution_orig, kernel_orig)
            inpt_val_convolution_orig = inpt_val_convolution_orig - convolution(grad_val_convolution_orig, kernel_orig)
            obj_convolution_orig.append(objective_function(inpt_convolution_orig, noisy_observations1).item())
            obj_val_convolution_orig.append(objective_function(inpt_val_convolution_orig, noisy_observations1_val).item())
        
        if do_pointwise_mom:
            inpt_cross_val_pointwise, inpt_cross_val_pointwise_m1 = inpt_cross_val_pointwise - pointwise_preconditioner_p * grad_cross_val_pointwise - pointwise_preconditioner_q * diff_cross_val_pointwise, inpt_cross_val_pointwise
            inpt_pointwise, inpt_pointwise_m1 = inpt_pointwise - pointwise_preconditioner_p * grad_pointwise - pointwise_preconditioner_q * diff_pointwise, inpt_pointwise
            obj_pointwise.append(objective_function(inpt_pointwise, noisy_observations1).item())
            inpt_val_pointwise, inpt_val_pointwise_m1 = inpt_val_pointwise - pointwise_preconditioner_p * grad_val_pointwise - pointwise_preconditioner_q * diff_val_pointwise, inpt_val_pointwise
            obj_val_pointwise.append(objective_function(inpt_val_pointwise, noisy_observations1_val).item())

        if do_scalar_mom:
            inpt_cross_val_scalar, inpt_cross_val_scalar_m1 = inpt_cross_val_scalar - scalar_step * grad_cross_val_scalar - beta_step * diff_cross_val_scalar, inpt_cross_val_scalar
            inpt_scalar, inpt_scalar_m1 = inpt_scalar - scalar_step * grad_scalar - beta_step * diff_scalar, inpt_scalar
            obj_scalar.append(objective_function(inpt_scalar, noisy_observations1).item())
            inpt_val_scalar, inpt_val_scalar_m1 = inpt_val_scalar - scalar_step * grad_val_scalar - beta_step * diff_val_scalar, inpt_val_scalar
            obj_val_scalar.append(objective_function(inpt_val_scalar, noisy_observations1_val).item())

        if do_convolution_mom:
            inpt_cross_val_convolution, inpt_cross_val_convolution_m1 = inpt_cross_val_convolution - convolution(grad_cross_val_convolution, kernel_p) - convolution(diff_cross_val_convolution, kernel_q), inpt_cross_val_convolution
            inpt_convolution, inpt_convolution_m1 = inpt_convolution - convolution(grad_convolution, kernel_p) - convolution(diff_convolution, kernel_q), inpt_convolution
            obj_convolution.append(objective_function(inpt_convolution, noisy_observations1).item())
            inpt_val_convolution, inpt_val_convolution_m1 = inpt_val_convolution - convolution(grad_val_convolution, kernel_p) - convolution(diff_val_convolution, kernel_q), inpt_val_convolution
            obj_val_convolution.append(objective_function(inpt_val_convolution, noisy_observations1_val).item())






        if k > start_plot_view - 1 or k % show_every == 0:

            plt.figure(figsize=(10, 8), dpi=300)
            if do_pointwise_mom:
                plt.semilogy(1+np.arange(0, len(obj_pointwise)), (-approx_min + np.array(obj_pointwise)), label='Pointwise HB', color='red')
            plt.semilogy(1+np.arange(0, len(obj_scalar)), (-approx_min + np.array(obj_scalar)), label='Scalar HB', color='blue')
            plt.semilogy(1+np.arange(0, len(obj_convolution)), (-approx_min + np.array(obj_convolution)), label=f'Convolution HB',  color='black')
            plt.semilogy(1+np.arange(0, len(obj_agd)), (-approx_min + np.array(obj_agd)), label='FISTA', color='yellow')
            if do_pointwise:
                plt.semilogy(1+np.arange(0, len(obj_pointwise_orig)), (-approx_min + np.array(obj_pointwise_orig)), label='Pointwise', linestyle='-.',  markersize=2, markevery=marker_every, color='red')
            if do_scalar:
                plt.semilogy(1+np.arange(0, len(obj_scalar_orig)), (-approx_min + np.array(obj_scalar_orig)), label='Scalar', linestyle='-.', markersize=2, markevery=marker_every, color='blue')
            if do_convolution:
                plt.semilogy(1+np.arange(0, len(obj_convolution_orig)), (-approx_min + np.array(obj_convolution_orig)), label=f'Convolution', linestyle='-.', markersize=2, markevery=marker_every, color='black')
            plt.xlabel('Iteration', fontsize=14)
            plt.ylabel(r'F(x_t) - F(x^*)', fontsize=14)
            plt.title(f'Training Convergence Plots for {train_name}', fontsize=16)
            plt.legend(fontsize=12, loc='upper right')
            plt.grid(True, which="both", linestyle='--', linewidth=0.5)
            plt.tight_layout()
            plt.show()


            plt.figure(figsize=(10, 8), dpi=300)
            if do_pointwise_mom:
                plt.loglog(1+np.arange(0, len(obj_pointwise)), (-approx_min + np.array(obj_pointwise)), label='Pointwise HB', color='red')
            if do_scalar_mom:
                plt.loglog(1+np.arange(0, len(obj_scalar)), (-approx_min + np.array(obj_scalar)), label='Scalar HB', color='blue')
            if do_convolution_mom:
                plt.loglog(1+np.arange(0, len(obj_convolution)), (-approx_min + np.array(obj_convolution)), label=f'Convolution HB',  color='black')
            plt.loglog(1+np.arange(0, len(obj_agd)), (-approx_min + np.array(obj_agd)), label='FISTA', color='yellow')
            if do_pointwise:
                plt.loglog(1+np.arange(0, len(obj_pointwise_orig)), (-approx_min + np.array(obj_pointwise_orig)), label='Pointwise', linestyle='-.',  markersize=2, markevery=marker_every, color='red')
            if do_scalar:
                plt.loglog(1+np.arange(0, len(obj_scalar_orig)), (-approx_min + np.array(obj_scalar_orig)), label='Scalar', linestyle='-.', markersize=2, markevery=marker_every, color='blue')
            if do_convolution:
                plt.loglog(1+np.arange(0, len(obj_convolution_orig)), (-approx_min + np.array(obj_convolution_orig)), label=f'Convolution', linestyle='-.', markersize=2, markevery=marker_every, color='black')
            plt.xlabel('Iteration', fontsize=14)
            plt.ylabel(r'F(x_t) - F(x^*)', fontsize=14)
            plt.title(f'Training Convergence Plots for {train_name}', fontsize=16)
            plt.legend(fontsize=12, loc='upper right')
            plt.grid(True, which="both", linestyle='--', linewidth=0.5)
            plt.tight_layout()
            plt.show()

            plt.figure(figsize=(10, 8), dpi=300)
            if do_pointwise_mom:
                plt.loglog(1+np.arange(0, len(obj_val_pointwise)), (-approx_min_val + np.array(obj_val_pointwise)), label='diagonal', color='red')
            if do_scalar_mom:
                plt.loglog(1+np.arange(0, len(obj_val_scalar)), (-approx_min_val + np.array(obj_val_scalar)), label='Scalar', color='blue')
            if do_convolution_mom:
                plt.loglog(1+np.arange(0, len(obj_val_convolution)), (-approx_min_val + np.array(obj_val_convolution)), label=f'Convolution - {kernel_height} x {kernel_width}',  color='black')
            plt.loglog(1+np.arange(0, len(obj_val_agd)), (-approx_min_val + np.array(obj_val_agd)), label='FISTA', color='yellow')
            if do_pointwise:
                plt.loglog(1+np.arange(0, len(obj_val_pointwise_orig)), (-approx_min_val + np.array(obj_val_pointwise_orig)), label='diagonal No Momentum', linestyle='-.',  markersize=2, markevery=marker_every, color='red')
            if do_scalar:
                plt.loglog(1+np.arange(0, len(obj_val_scalar_orig)), (-approx_min_val + np.array(obj_val_scalar_orig)), label='Scalar No Momentum', linestyle='-.', markersize=2, markevery=marker_every, color='blue')
            if do_convolution:
                plt.loglog(1+np.arange(0, len(obj_val_convolution_orig)), (-approx_min_val + np.array(obj_val_convolution_orig)), label=f'Convolution No Momentum - {kernel_height} x {kernel_width}', linestyle='-.', markersize=2, markevery=marker_every, color='black')
            plt.xlabel('Iteration', fontsize=14)
            plt.ylabel(r'F(x_t) - F(x^*)', fontsize=14)
            #plt.ylim(1e-5, None)
            plt.title(f'Test Convergence Plots for {train_name}', fontsize=16)
            plt.legend(fontsize=12, loc='upper right')
            plt.grid(True, which="both", linestyle='--', linewidth=0.5)
            plt.tight_layout()
            plt.show()



            plt.imshow(kernel_p.squeeze().detach().cpu().numpy(), cmap='seismic')
            plt.colorbar()
            plt.title(f'Kernel p Iteration {k}')
            plt.show()

            plt.imshow(kernel_q.squeeze().detach().cpu().numpy(), cmap='seismic')
            plt.colorbar()
            plt.title(f'Kernel q Iteration {k}')
            plt.show()

            try:
                dict_scalar_p[0] = dict_scalar_p[0].item()
                dict_scalar_q[0] = dict_scalar_q[0].item()
            except:
                pass

            plt.plot([dict_scalar_p[i] for i in dict_scalar_p], label='p')
            plt.plot([dict_scalar_q[i] for i in dict_scalar_q], label='q')
            plt.axhline(y=1, color='k', linestyle='--')
            plt.axhline(y=4*one_over_L, color='red', linestyle='--', label='4/L')
            plt.title(f'Alpha and Beta')
            plt.legend()
            plt.show()






