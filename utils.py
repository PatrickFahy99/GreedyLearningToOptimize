import torch
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def convolution_impl(x, kernel):#, pad='upper left'):
    # Input shapes
    batch, in_channels, h, w = x.shape
    _, _, kh, kw = kernel.shape

    padding_amount_x1 = kernel.shape[-1]//2
    padding_amount_x2 = (kernel.shape[-1] - 1)//2
    padding_amount_kernel1 = x.shape[-1]//2
    padding_amount_kernel2 = (x.shape[-1] - 1)//2

    x_padded = F.pad(x, (padding_amount_x1, padding_amount_x2, padding_amount_x1, padding_amount_x2), mode='constant', value=0)

    if kernel.shape[-1] % 2 == 1:
        kernel = kernel.flip([2, 3])
        kernel_padded = F.pad(kernel, (padding_amount_kernel1, padding_amount_kernel2, padding_amount_kernel1, padding_amount_kernel2), mode='constant', value=0)

    else:
        kernel_padded = F.pad(kernel, (padding_amount_kernel1, padding_amount_kernel2, padding_amount_kernel1, padding_amount_kernel2), mode='constant', value=0)
        # Flip kernel (PyTorch conv2d does cross-correlation, so we flip here)
        kernel_padded = kernel_padded.flip([2, 3])

    # Compute FFTs
    x_fft = torch.fft.fft2(x_padded)
    kernel_fft = torch.fft.fft2(torch.fft.ifftshift(kernel_padded, dim=(-2, -1)))
    
    # Multiply and inverse FFT
    full_conv = torch.fft.ifft2(x_fft * kernel_fft).real
    
    result = full_conv[:, :, 
                       (kh - 1) // 2 : (kh - 1) // 2 + h,
                       (kw - 1) // 2 : (kw - 1) // 2 + w]
    
    return result


def convolution_adjoint_impl(x, kernel, output_length='same'): #pad='upper left'

    conv = convolution_impl(x, kernel)#, pad=pad)
    #conv = convolution_impl(x, kernel.flip([2, 3]), pad=pad)

    if not isinstance(output_length, str):
        if (output_length % 2 != 0) and (x.shape[-1] % 2 == 0):
            conv = shift_up_left(conv)

    if output_length == 'same':
        return conv
    return crop_center(conv, output_length)



    
def convolution_pytorch(x, kernel):
    padding_amount1 = kernel.shape[-1]//2
    padding_amount2 = (kernel.shape[-1] - 1)//2
    return F.conv2d(F.pad(x, (padding_amount1, padding_amount2, padding_amount1, padding_amount2), mode='constant', value=0), kernel)




def crop_center(tensor, output_length):
    h = output_length
    w = h
    N, C, H, W = tensor.shape
    start_h = (H - h) // 2
    start_w = (W - w) // 2
    return tensor[:, :, start_h:start_h + h, start_w:start_w + w]


def shift_up_left(tensor):
    padded = F.pad(tensor, (0, 1, 0, 1))  
    shifted = padded[:, :, 1:, 1:]  
    return shifted




