# 环境自检脚本：验证本机 GPU 的 PyTorch 前向/反向计算和 TensorFlow 的 CPU 计算，
# 用于准备旧版微软实验环境。它只检查环境，不属于课程注释范围，也不会修改任何文件。
import torch, torchvision
# 打印 PyTorch 版本、它编译时使用的 CUDA 版本，以及当前识别到的显卡名称。
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
# 在显卡上创建 256×256 的全 1 张量，并开启梯度记录，后面求它的梯度。
x = torch.ones((256,256), device="cuda", requires_grad=True)
# x @ x 的每个元素都是 256 个 1 相乘再求和；再取所有元素的平均，得到标量 y。
y = (x @ x).mean()
# 反向传播：y 对 x 的梯度应为 2/256（矩阵乘法和平均的链式结果）。
y.backward()
# 同时核对：y 的数值为 256、梯度保存在显卡上、每个梯度元素与 2/256 一致。
assert y.item() == 256 and x.grad.is_cuda and torch.allclose(x.grad, torch.full_like(x, 2/256))
print("GPU 前向和反向计算通过", y.item())
# TensorFlow 部分只需在 CPU 上验证：2×3 的全 1 张量求和应等于 6。
import tensorflow as tf
assert tf.reduce_sum(tf.ones((2,3))).numpy() == 6
# 打印 TensorFlow 版本，确认 CPU 基础计算通过。
print("TensorFlow",tf.__version__, "CPU 计算通过")
