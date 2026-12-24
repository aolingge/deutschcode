import torch, torchvision
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.ones((256,256), device="cuda", requires_grad=True)
y = (x @ x).mean()
y.backward()
assert y.item() == 256 and x.grad.is_cuda and torch.allclose(x.grad, torch.full_like(x, 2/256))
print("GPU 前向和反向计算通过", y.item())
import tensorflow as tf
assert tf.reduce_sum(tf.ones((2,3))).numpy() == 6
print("TensorFlow",tf.__version__, "CPU 计算通过")
