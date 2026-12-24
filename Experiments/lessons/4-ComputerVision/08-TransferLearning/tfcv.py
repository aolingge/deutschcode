# Tensorflow Computer Vision Helper
# 文件说明：TensorFlow/Keras 计算机视觉实验的公共辅助模块（07-ConvNets 与 08-TransferLearning 共用同一份）。
# 提供卷积核可视化、训练曲线绘制、数据集展示、坏图清理、猫狗数据集加载等工具函数。
# 阅读提示：下面只增加了中文注释，没有改动任何可执行语句；函数行为与原课程一致。

# 导入 TensorFlow 与 Keras 高层 API，以及数组、绘图、图像处理和文件操作所需库。
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob
import os
import zipfile

# 可视化一个 3×3 卷积核作用于若干张图的效果：第一行原图，第二行卷积响应图，最后一列显示卷积核。
# 参数：data 是形如 (N,28,28) 的灰度图像数组/张量；t 是 3×3 卷积核（嵌套列表或数组）；title 是总标题。
def plot_convolution(data,t,title=''):
    # 2 行 (len(data)+1) 列子图：每张样本占一列，最后多出的一列用于显示卷积核本身。
    fig, ax = plt.subplots(2,len(data)+1,figsize=(8,3))
    fig.suptitle(title,fontsize=16)
    # tf.nn.conv2d 要求的卷积核形状是 (高, 宽, 输入通道, 输出通道)；t 是 (3,3)，连续两次 expand_dims 后变成 (3,3,1,1)。
    tt = np.expand_dims(np.expand_dims(t,2),2)
    for i,im in enumerate(data):
        # 第一行显示原始灰度图 im（形状 (28,28)）。
        ax[0][i].imshow(im)
        # 单张图 im (28,28) 先扩成 (28,28,1) 再在最前面加批次维变成 (1,28,28,1)，与 conv2d 的输入格式 NHWC 匹配。
        ximg = np.expand_dims(np.expand_dims(im,2),0)
        # tf.nn.conv2d(输入, 卷积核, strides=1, padding='SAME')：步长 1，'SAME' 自动补零使输出仍为 28×28。
        cim = tf.nn.conv2d(ximg,tt,1,'SAME')
        # cim 形状 (1,28,28,1)，cim[0][:,:,0] 取出 (28,28) 响应图显示在第二行。
        ax[1][i].imshow(cim[0][:,:,0])
        ax[0][i].axis('off')
        ax[1][i].axis('off')
    # 第一行最后一列显示卷积核权重矩阵 t 本身；第二行最后一列留空。
    ax[0,-1].imshow(t)
    ax[0,-1].axis('off')
    ax[1,-1].axis('off')
    #plt.tight_layout()
    plt.show()

# 画 Keras 训练历史：左图准确率（acc 与 val_acc），右图损失（loss 与 val_loss）。
# 参数 hist 是 model.fit(...) 返回的 History 对象，hist.history 是字典，键为 'acc'、'val_acc'、'loss'、'val_loss' 等。
def plot_results(hist):
    fig,ax = plt.subplots(1,2,figsize=(15,3))
    ax[0].set_title('Accuracy')
    ax[1].set_title('Loss')
    # 分别把训练准确率与验证准确率随 epoch 的列表画到左图；两条曲线的差距可用来判断是否过拟合。
    for x in ['acc','val_acc']:
        ax[0].plot(hist.history[x])
    # 把训练损失与验证损失画到右图；损失应持续下降，若 val_loss 回升则可能过拟合。
    for x in ['loss','val_loss']:
        ax[1].plot(hist.history[x])
    plt.show()

# 显示数据集前 n 张图（默认 10 张）及可选类别标题。
# 参数：dataset 是形如 (N,H,W,C) 的图像数组；labels 是与之一一对应的标签（可能是 (N,1) 形状）；n 展示张数；classes 是类别名列表。
def display_dataset(dataset, labels=None, n=10, classes=None):
    fig,ax = plt.subplots(1,n,figsize=(15,3))
    for i in range(n):
        # 直接显示第 i 张图；隐藏坐标轴刻度。
        ax[i].imshow(dataset[i])
        ax[i].axis('off')
        # 同时给了类别名和标签时，用 classes[labels[i][0]] 把整数标签转成类别名当标题（labels[i] 是长度为 1 的数组，所以取 [0]）。
        if classes is not None and labels is not None:
            ax[i].set_title(classes[labels[i][0]])

# 检查单个图片文件：PIL 能打开、verify 通过并且格式确实是 JPEG 才返回 True，否则 False。
# 参数 fn 是图片路径。除了损坏图片，扩展名为 .jpg 但实际是其他格式（如 PNG/GIF）的也会被判为 False，后面会被删除。
def check_image(fn):
    try:
        im = Image.open(fn)
        im.verify()
        return im.format=='JPEG'
    except Exception:
        return False
    
# 扫描某路径通配符匹配的图片文件，逐个检查；损坏、格式不对或打不开的文件打印后删除，防止后续加载数据集报错。
def check_image_dir(path):
    for fn in glob.glob(path):
        if not check_image(fn):
            print("Corrupt image or wrong format: {}".format(fn))
            os.remove(fn)

# 加载 Kaggle Cats vs Dogs 猫狗数据集并生成 TensorFlow 的 tf.data.Dataset 训练集与验证集。
# 参数 batch_size：每批图片数量（默认 64）。返回 (ds_train, ds_test)，每个元素是 (图片批次, 标签批次)，
# 图片形状 (B,224,224,3)、像素 0~255，标签形状 (B,1)（由目录名 Cat/Dog 自动编码为 0/1）。
def load_cats_dogs_dataset(batch_size=64):
    # 没解压过就先解压 data/kagglecatsanddogs_3367a.zip 到 data/，得到 data/PetImages/Cat 与 data/PetImages/Dog。
    if not os.path.exists('data/PetImages'):
        print("Extracting the dataset")
        with zipfile.ZipFile('data/kagglecatsanddogs_3367a.zip', 'r') as zip_ref:
            zip_ref.extractall('data')
    print("Checking dataset")
    # 清理两个类别目录下的坏图/非 JPEG 文件，避免读取时抛出 "image file is truncated" 等异常。
    check_image_dir('data/PetImages/Cat/*.jpg')
    check_image_dir('data/PetImages/Dog/*.jpg')
    data_dir = 'data/PetImages'
    print("Loading dataset")
    # image_dataset_from_directory 按子目录名自动生成类别标签；validation_split=0.2 取 20% 做验证；
    # subset='training' 取剩下 80%；seed=13 固定随机划分，image_size=(224,224) 自动缩放每张图，batch_size 每批张数。
    ds_train = keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split = 0.2,
        subset = 'training',
        seed = 13,
        image_size = (224,224),
        batch_size = batch_size
    )
    # 验证/测试集：必须用与上面相同的 validation_split 和 seed=13、subset='validation'，才能和训练集互补且不重叠。
    ds_test = keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split = 0.2,
        subset = 'validation',
        seed = 13,
        image_size = (224,224),
        batch_size = batch_size
    )
    # 返回两个 tf.data.Dataset；它们默认不打乱（shuffle 未开启），后续可调用 .map(...) 做预处理/归一化。
    return ds_train,ds_test
