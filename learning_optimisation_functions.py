import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm 
from utils import crop_center

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def power_method_func(op, adjoint_op, shape, maxiter=100, rtol=1e-5, atol=1e-8, device='cuda', dtype=torch.float32):

    maxiter, maxiter_in = int(maxiter), maxiter

    if adjoint_op is op:
        use_normal = False
        ncalls = maxiter
        
    else:
        use_normal = True
        ncalls = maxiter // 2
        if ncalls * 2 != maxiter:
            raise ValueError('``maxiter`` must be an even number for '
                             'non-self-adjoint operator, got {}'
                             ''.format(maxiter_in))

    x =  torch.randn((shape), device=device).to(dtype=dtype)

    x_norm = torch.norm(x)
    if x_norm == 0:
        raise ValueError('``xstart`` must be nonzero')
    x /= x_norm

    # utility to calculate opnorm from xnorm
    def calc_opnorm(x_norm):
        if use_normal:
            return torch.sqrt(x_norm)
        else:
            return x_norm

    opnorm = calc_opnorm(x_norm)

    for i in range(ncalls):
        if use_normal:
            x = adjoint_op(op(x))
        else:
            x = op(x)

        # Calculate x norm and verify it is valid
        x_norm = torch.norm(x)
        if x_norm == 0:
            raise ValueError('reached ``x=0`` after {} iterations'.format(i))

        # Calculate opnorm
        opnorm, opnorm_old = calc_opnorm(x_norm), opnorm

        x /= x_norm

    return opnorm




def unsupervised_optimisation_validation(objective, grad_func, objective_val, grad_func_val, x, x_val, p_init, L, approx_min, approx_min_val, Bkt, Bkt_adjoint, Bkt_list, Bkt_adjoint_list, Bkt_val, max_iter=10, tol=1e-10, verbose=True, lmbda=0, p_tilde=0, manual=True, positivity=False, scale_L=1.0, until_nonmonotonic=False, early_stop=True, relu=False):

    try:
        L.item()
        L = [L for _ in range(x.shape[0])]
        
    except:
        pass
    p = p_init.clone().detach().to(dtype=x.dtype)
    p_prev = p_init.clone().detach().to(dtype=x.dtype)
    p_min = p.clone()
    p_min_cross_val = p.clone()
    try:
        if p_tilde == 0:
            p_tilde = torch.zeros_like(p)
    except:
        pass
    
    L_smooth_p = 0
    for i in tqdm(range(x.shape[0])):
        L_smooth_p += scale_L*1.01*L[i] * power_method_func(Bkt_list[i], Bkt_adjoint_list[i], p.shape, dtype=x.dtype, maxiter=1000)**2/x.shape[0]

    print('L smooth p', L_smooth_p)
    step_size_p = 1 / (lmbda + L_smooth_p)

    print(f'lmbda equals {lmbda}')
    obj_lst = [objective(x - Bkt(p)).item() + 0.5*lmbda*torch.norm(p - p_tilde).item()**2]
    obj_lst_cross_val = [objective_val(x_val - Bkt_val(p)).item() + 0.5*lmbda*torch.norm(p - p_tilde).item()**2]
    norm_lst = []
    tnew = 0

    counter = 0
    
    min_func_val = obj_lst[0]
    min_func_cross_val = obj_lst_cross_val[0]

    print('lmbda', lmbda, 'initial regularisation', 0.5*lmbda*torch.norm(p - p_tilde).item()**2)
    
    print('step size p', step_size_p)
    for _ in tqdm(range(max_iter)):

        tnew, told = (1 + np.sqrt(1 + 4*tnew**2))/2, tnew
    
        alphat = (told - 1)/tnew
        if manual:
            p_to_calc = p
        else:
            p_to_calc = p.clone().requires_grad_(True)
        ykp = p_to_calc + alphat*(p_to_calc - p_prev)
        
        if manual:
            aut = -torch.mean(Bkt_adjoint(grad_func(x - Bkt(ykp))), dim=0).unsqueeze(0)#-torch.mean(convolution_adjoint_new(grad_f_current, new_grad.view(1, N, shape_w, shape_h), groups=N), dim=1).unsqueeze(0)[:,:, (shape_w - kernel_width)//2 :  (shape_w + kernel_width)//2,  (shape_w - kernel_width)//2 :  (shape_w + kernel_width)//2]

        else:
            aut = torch.autograd.grad(objective(x - Bkt(ykp)), ykp)[0].detach()#/x.shape[0]


        p_grad = lmbda * (ykp - p_tilde) + aut
        
        p, p_prev = ykp - step_size_p*p_grad, p

        if positivity:
            p = torch.clamp(p, min=0)

        if relu:
            x_new = torch.clamp(x - Bkt(p), min=0)
            x_new_val = torch.clamp(x_val - Bkt_val(p), min=0)
        else:
            x_new = x - Bkt(p)
            x_new_val = x_val - Bkt_val(p)

        if _ % 10 == 0:
            new_f = objective(x_new).item() + 0.5*lmbda*torch.norm(p - p_tilde).item()**2

            obj_lst.append(new_f)
            norm_lst.append(torch.norm(p_grad).item())

            new_f_cross_val = objective_val(x_new_val).item() + 0.5*lmbda*torch.norm(p - p_tilde).item()**2
            obj_lst_cross_val.append(new_f_cross_val)

            if until_nonmonotonic:
                if new_f > min_func_val:
                    if manual:
                        return p_min
                    return p_min
            
            if new_f < min_func_val:
                min_func_val = new_f
                p_min = p.clone()
            
            if new_f_cross_val < min_func_cross_val:
                counter = 0
                min_func_cross_val = new_f_cross_val
                p_min_cross_val = p.clone()

            else:

                counter += 1
                if counter > 10 and early_stop:
                    plt.semilogy(-approx_min + np.array(obj_lst), label='Train')
                    plt.semilogy(-approx_min_val + np.array(obj_lst_cross_val), label='Validation')
                    plt.legend()
                    plt.title('Objective Function Value p')
                    plt.show()
                    if manual:
                        return p_min_cross_val
                    return p_min_cross_val.detach()
      
        if _ == 0:
            init_norm = torch.norm(p_grad)
        if torch.norm(p_grad)/init_norm < tol:
            break
                    
    if verbose:

        plt.semilogy(-approx_min + np.array(obj_lst), label='Train')
        plt.semilogy(-approx_min_val + np.array(obj_lst_cross_val), label='Validation')
        plt.legend()
        plt.title('Objective Function Value p')
        plt.show()

        plt.semilogy(-approx_min_val + np.array(obj_lst_cross_val), label='Validation')
        plt.legend()
        plt.title('Objective Function Value p')
        plt.show()

        plt.semilogy(-approx_min + np.array(obj_lst), label='Train')
        plt.legend()
        plt.title('Objective Function Value p')
        plt.show()

    if manual: 
        return p_min_cross_val
    else:

        return p_min_cross_val.detach()
    



def unsupervised_alternating_optimisation_validation(objective, grad_func, objective_val, grad_func_val, x, x_val, p_init_1, p_init_2, L, approx_min, approx_min_val, Bkt_1, Bkt_adjoint_1, Bkt_list_1, Bkt_adjoint_list_1, Bkt_2, Bkt_adjoint_2, Bkt_list_2, Bkt_adjoint_list_2, Bkt_1_val, Bkt_2_val, max_iter, outer_iterations, max_iter_after=None, verbose=True, manual=True, scale_L=1.0, positive_p=False, show_all=False, alternating=True, until_nonmonotonic=False, reg1=0., reg2=0., p_tilde=0, q_tilde=0, early_stop=True, relu=False):


    try:
        L.item()
        L = [L for _ in range(x.shape[0])]
    except:
        pass
    p_1 = p_init_1.clone().detach().to(dtype=x.dtype)
    
    p_2 = p_init_2.clone().detach().to(dtype=x.dtype)
    
    L_smooth_p_1 = 0
    for i in tqdm(range(x.shape[0])):
        L_smooth_p_1 += scale_L*1.01*L[i] * power_method_func(Bkt_list_1[i], Bkt_adjoint_list_1[i], p_1.shape, dtype=x.dtype, maxiter=100)**2/x.shape[0]

    L_smooth_p_1 += reg1
    print('L smooth p 1', L_smooth_p_1)
    step_size_p_1 = 1 / (L_smooth_p_1)

    L_smooth_p_2 = 0
    for i in tqdm(range(x.shape[0])):
        L_smooth_p_2 += scale_L*1.01*L[i] * power_method_func(Bkt_list_2[i], Bkt_adjoint_list_2[i], p_2.shape, dtype=x.dtype, maxiter=100)**2/x.shape[0]
    L_smooth_p_2 += reg2

    print('L smooth p 2', L_smooth_p_2)

    step_size_p_2 = 1 / (L_smooth_p_2)
    
    print('step size 1', step_size_p_1, 'step size 2', step_size_p_2)

    try:
        if p_tilde == 0:
            p_tilde = torch.zeros_like(p)
    except:
        pass

    try:
        if q_tilde == 0:
            q_tilde = torch.zeros_like(q)
    except:
        pass
    
    if relu:
        x_new = torch.clamp(x - Bkt_1(p_1) - Bkt_2(p_2), min=0)
        x_new_val = torch.clamp(x_val - Bkt_1_val(p_1) - Bkt_2_val(p_2), min=0)
    else:
        x_new = x - Bkt_1(p_1) - Bkt_2(p_2)
        x_new_val = x_val - Bkt_1_val(p_1) - Bkt_2_val(p_2)

    obj_lst = [objective(x_new) .item() + 0.5*reg1*torch.norm(p_1 - p_tilde).item()**2 + 0.5*reg2*torch.norm(p_2 - q_tilde).item()**2]
    obj_list_cross_val = [objective_val(x_new_val).item() + 0.5*reg1*torch.norm(p_1 - p_tilde).item()**2 + 0.5*reg2*torch.norm(p_2 - q_tilde).item()**2]

    for _ in range(outer_iterations):
        print('NEXT OUTER ITERATION', _)
        if relu:
            x_next_func_1 = lambda p: torch.clamp(x - Bkt_1(p) - Bkt_2(p_2), min=0)
            x_next_func_1_val = lambda p: torch.clamp(x_val - Bkt_1_val(p) - Bkt_2_val(p_2), min=0)
        else:
            x_next_func_1 = lambda p: x - Bkt_1(p) - Bkt_2(p_2)
            x_next_func_1_val = lambda p: x_val - Bkt_1_val(p) - Bkt_2_val(p_2)
        if _ == 0:
            p_1, diff_obj_val_fraction1 = inner_iterations_validation(x_next_func_1, x_next_func_1_val, p_1, Bkt_adjoint_1, objective, grad_func, objective_val, grad_func_val, step_size_p_1, approx_min, approx_min_val, max_iter, verbose, positive_p, manual=manual, show_all=show_all, alternating=alternating, until_nonmonotonic=until_nonmonotonic, reg_const=reg1, p_tilde=p_tilde, early_stop=early_stop)
        else:
            p_1, diff_obj_val_fraction1 = inner_iterations_validation(x_next_func_1, x_next_func_1_val, p_1, Bkt_adjoint_1, objective, grad_func, objective_val, grad_func_val, step_size_p_1, approx_min, approx_min_val, max_iter, verbose, positive_p, manual=manual, show_all=show_all, alternating=alternating, until_nonmonotonic=until_nonmonotonic, reg_const=reg1, p_tilde=p_tilde, early_stop=early_stop)
        if relu:
            x_next_func_2 = lambda p: torch.clamp(x - Bkt_1(p_1) - Bkt_2(p), min=0)
            x_next_func_2_val = lambda p: torch.clamp(x_val - Bkt_1_val(p_1) - Bkt_2_val(p), min=0)
        else:
            x_next_func_2 = lambda p: x - Bkt_1(p_1) - Bkt_2(p)     
            x_next_func_2_val = lambda p: x_val - Bkt_1_val(p_1) - Bkt_2_val(p) 
        if _ == 0:
            p_2, diff_obj_val_fraction2 = inner_iterations_validation(x_next_func_2, x_next_func_2_val, p_2, Bkt_adjoint_2, objective, grad_func, objective_val, grad_func_val, step_size_p_2, approx_min, approx_min_val, max_iter, verbose, positive_p, manual=manual, show_all=show_all, alternating=alternating, until_nonmonotonic=until_nonmonotonic, reg_const=reg2, p_tilde=q_tilde, early_stop=early_stop)
        else:
            p_2, diff_obj_val_fraction2 = inner_iterations_validation(x_next_func_2, x_next_func_2_val, p_2, Bkt_adjoint_2, objective, grad_func, objective_val, grad_func_val, step_size_p_2, approx_min, approx_min_val, max_iter, verbose, positive_p, manual=manual, show_all=show_all, alternating=alternating, until_nonmonotonic=until_nonmonotonic, reg_const=reg2, p_tilde=q_tilde, early_stop=early_stop)
        obj_lst.append(objective(x_next_func_2(p_2)).item() + 0.5*reg1*torch.norm(p_1 - p_tilde).item()**2 + 0.5*reg2*torch.norm(p_2 - q_tilde).item()**2)
        obj_list_cross_val.append(objective_val(x_next_func_2_val(p_2)).item() + 0.5*reg1*torch.norm(p_1 - p_tilde).item()**2 + 0.5*reg2*torch.norm(p_2 - q_tilde).item()**2)
        
        if _ > 1 and diff_obj_val_fraction1 + diff_obj_val_fraction2 < 1e-5:
            print('Diff obj val fraction 1', diff_obj_val_fraction1)
            print('Diff obj val fraction 2', diff_obj_val_fraction2)
            print('Stopping condition met')
            break

    plt.semilogy(-approx_min + np.array(obj_lst), label='train')
    plt.semilogy(-approx_min_val + np.array(obj_list_cross_val), label='val')
    plt.legend()
    plt.title('Objective Function Value p')
    plt.show()

    plt.semilogy(-approx_min + np.array(obj_lst), label='train')
    plt.legend()
    plt.title('Objective Function Value p')
    plt.show()

    plt.semilogy(-approx_min_val + np.array(obj_list_cross_val), label='val')
    plt.legend()
    plt.title('Objective Function Value p')
    plt.show()

    if manual: 
        return p_1, p_2#.detach()
    else:  
        return p_1.detach(), p_2.detach()

    
    
    
def inner_iterations_validation(x_next_func, x_next_func_val, p, Bkt_adjoint, objective, grad_func, objective_val, grad_func_val, step_size, approx_min, approx_min_val, max_iter, verbose, positive_p=False, manual=True, show_all=False, alternating=False, until_nonmonotonic=False, reg_const=0., p_tilde=0, early_stop=True):

    try:
        if p_tilde == 0:
            p_tilde = torch.zeros_like(p)
    except:
        pass

    # Initial objective value
    obj_lst = [objective(x_next_func(p)).item() + 0.5*reg_const*torch.norm(p - p_tilde).item()**2]
    obj_lst_cross_val = [objective_val(x_next_func_val(p)).item() + 0.5*reg_const*torch.norm(p - p_tilde).item()**2]
    norm_lst = []
    tnew = 0
    
    p_min = p.clone()
    p_min_cross_val = p.clone()
    min_func_val = obj_lst[0]
    min_func_val_reg = obj_lst[0] + (reg_const/2)*torch.norm(p-p_tilde).item()**2

    min_func_cross_val = obj_lst_cross_val[0]

    counter = 0

    differences_list = []
    
    p_prev = p.clone()
    if reg_const > 0:
        obj_lst_reg = [obj_lst[0] + (reg_const/2)*torch.norm(p-p_tilde).item()**2]

    for _ in tqdm(range(max_iter)):

        tnew, told = (1 + np.sqrt(1 + 4*tnew**2))/2, tnew
    
        alphat = (told - 1)/tnew
        if manual:
            p_to_calc = p
        else:
            p_to_calc = p.clone().requires_grad_(True)
        ykp = p_to_calc + alphat*(p_to_calc - p_prev)
        
        if manual:
            p_grad = reg_const*(ykp-p_tilde) -torch.mean(Bkt_adjoint(grad_func(x_next_func(ykp))), dim=0).unsqueeze(0)#-torch.mean(convolution_adjoint_new(grad_f_current, new_grad.view(1, N, shape_w, shape_h), groups=N), dim=1).unsqueeze(0)[:,:, (shape_w - kernel_width)//2 :  (shape_w + kernel_width)//2,  (shape_w - kernel_width)//2 :  (shape_w + kernel_width)//2]
        else:
            p_grad = torch.autograd.grad((reg_const/2)*torch.norm(ykp - p_tilde)**2 + objective(x_next_func(ykp)), ykp)[0].detach()


        p, p_prev = ykp - step_size*p_grad, p
        

        if positive_p:
 
            p = positive_constraint(p)

        if _ % 10 == 0:
            new_f = objective(x_next_func(p)).item() + 0.5*reg_const*torch.norm(p - p_tilde).item()**2
            new_f_cross_val = objective_val(x_next_func_val(p)).item() + 0.5*reg_const*torch.norm(p - p_tilde).item()**2
            
            if reg_const > 0:
                new_f_reg = new_f + (reg_const/2)*torch.norm(p-p_tilde).item()**2
                obj_lst_reg.append(new_f_reg)

            obj_lst.append(new_f)
            norm_lst.append(torch.norm(p_grad).item())

            obj_lst_cross_val.append(new_f_cross_val)
            
            if until_nonmonotonic:
                if new_f > min_func_val:
                    if manual:
                        return p_min
                    return p_min

            if new_f_cross_val < min_func_cross_val:
                counter = 0
                min_func_cross_val = new_f_cross_val
                p_min_cross_val = p.clone()
            else:
                counter += 1
                if counter > 10 and early_stop:
                    plt.semilogy(-approx_min + np.array(obj_lst), label='train')
                    plt.semilogy(-approx_min_val + np.array(obj_lst_cross_val), label='val')
                    plt.title('Inner iterations Objective Function Value p')
                    plt.legend()
                    plt.show()

                    print('diff in obj cross val fraction', (obj_lst_cross_val[0]-min(obj_lst_cross_val))/min(obj_lst_cross_val))
                    diff_obj_val_fraction = (obj_lst_cross_val[0]-min(obj_lst_cross_val))/min(obj_lst_cross_val)
                    print('differences list', differences_list)
                    if manual:
                        return p_min_cross_val, diff_obj_val_fraction
                    return p_min_cross_val.detach(), diff_obj_val_fraction
            
            differences_list.append(np.abs(obj_lst_cross_val[-2]-obj_lst_cross_val[-1])/obj_lst_cross_val[-1])
                

            if _ >= 50:
                new_dif = np.abs(obj_lst_cross_val[-2]-obj_lst_cross_val[-1])/obj_lst_cross_val[-1]
                if new_dif < 1e-6 and np.abs(obj_lst_cross_val[-3]-obj_lst_cross_val[-2])/obj_lst_cross_val[-2] >= new_dif:
                    print('Stopping condition met - small differences')
                    break

            if reg_const > 0:
                if new_f_reg < min_func_val_reg:
                    min_func_val = new_f_reg
                    p_min = p.clone()
            else:
                if new_f < min_func_val:
                    min_func_val = new_f
                    p_min = p.clone()

    if not alternating:
        if verbose:

            plt.semilogy(-approx_min + np.array(obj_lst), label='train')
            plt.semilogy(-approx_min_val + np.array(obj_lst_cross_val), label='val')
            plt.title('Inner iterations Objective Function Value p')
            plt.legend()
            plt.show()

    print('diff in obj cross val fraction', (obj_lst_cross_val[0]-min(obj_lst_cross_val))/min(obj_lst_cross_val))
    diff_obj_val_fraction = (obj_lst_cross_val[0]-min(obj_lst_cross_val))/min(obj_lst_cross_val)
    print('differences list', differences_list)
    if manual: 
        return p_min_cross_val, diff_obj_val_fraction
    else:
        return p_min_cross_val.detach(), diff_obj_val_fraction

