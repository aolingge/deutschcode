  
# 文件说明：PyTorch 计算机视觉实验的公共辅助模块（07-ConvNets 与 08-TransferLearning 共用同一份）。
# 把“加载数据、训练一轮、验证、画曲线、可视化卷积核、检查坏图”等重复逻辑封装成函数，
# 这样各课 Notebook 只需几行代码就能复用同一套训练/绘图流程。
# 阅读提示：下面只增加了中文注释，没有改动任何可执行语句；函数行为与原课程一致。

# 若本机有可用的 NVIDIA GPU（torch.cuda.is_available() 为 True），就把 default_device 设为 'cuda'，否则用 'cpu'。
# 之后模型和数据都用 .to(default_device) 搬到同一设备，否则会报“张量不在同一设备”的错误。
import builtins
import torch
import torch.nn as nn
from torch.utils import data
import torchvision
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import glob
import os
import zipfile 

default_device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 加载 MNIST 手写数字数据集，并把数据集与 DataLoader 挂到 builtins 上成为全局变量
# （data_train、data_test、train_loader、test_loader），这样 Notebook 无需显式 import 就能直接引用这些名字。
# 参数 batch_size：每个小批次包含多少张图，默认 64。
def load_mnist(batch_size=64):
    # train=True 取 60000 张训练图；ToTensor() 把 PIL 图片转成形状 (1,28,28)、取值 0~1 的 float32 张量，并自动加通道维。
    builtins.data_train = torchvision.datasets.MNIST('./data',
        download=True,train=True,transform=ToTensor())
    # train=False 取 10000 张测试图；download=True 表示 ./data 下没有数据时会自动下载。
    builtins.data_test = torchvision.datasets.MNIST('./data',
        download=True,train=False,transform=ToTensor())
    # DataLoader 负责按 batch_size 打包、打乱与并行取数；训练时每批得到 features (B,1,28,28) 和 labels (B,)。
    builtins.train_loader = torch.utils.data.DataLoader(data_train,batch_size=batch_size)
    builtins.test_loader = torch.utils.data.DataLoader(data_test,batch_size=batch_size)
    
# 训练一个 epoch（把训练集完整过一遍），返回 (平均损失, 平均准确率)。
# 参数：net 模型；dataloader 训练数据加载器；lr 学习率（仅当未传 optimizer 时用于新建 Adam）；
#       optimizer 外部传入的优化器（例如 SGD，会跨 epoch 保留动量状态）；loss_fn 损失函数，默认 NLLLoss（要求输入为 log 概率）。
def train_epoch(net,dataloader,lr=0.01,optimizer=None,loss_fn = nn.NLLLoss()):
    # 如果调用者没有提供 optimizer，就用 Adam 新建一个，学习率为 lr；否则直接复用传入的 optimizer。
    optimizer = optimizer or torch.optim.Adam(net.parameters(),lr=lr)
    # 切换到训练模式：启用 Dropout 等训练期行为，并让 BatchNorm 使用当前批次统计量。
    net.train()
    # total_loss 累加每批损失；acc 累加预测正确的样本数；count 累加已看到的样本总数。
    total_loss,acc,count = 0,0,0
    # 逐个批次遍历训练数据：features 是一批输入图像，labels 是这批的真实类别下标（0~9）。
    for features,labels in dataloader:
        # 清空上一步累积的梯度；PyTorch 梯度默认累加，不清零会把历史梯度带进来。
        optimizer.zero_grad()
        # 把标签搬到计算设备；输入同样 .to(default_device) 后送入网络前向计算，得到每个样本的 10 类输出。
        lbls = labels.to(default_device)
        out = net(features.to(default_device))
        # 计算损失：默认 NLLLoss 把模型输出的 log 概率与真实类别算负对数似然。
        loss = loss_fn(out,lbls) #cross_entropy(out,labels)
        # 反向传播：autograd 沿计算图自动求出损失对所有可训练参数的梯度。
        loss.backward()
        # 优化器根据刚求出的梯度更新参数（一步梯度下降）。
        optimizer.step()
        # loss 是 0 维张量，先累加，最后统一 .item() 取出 Python 数值再除以样本数求平均。
        total_loss+=loss
        # torch.max(out,1) 沿类别维取最大值，返回 (最大值, 下标)，下标即预测类别。
        _,predicted = torch.max(out,1)
        # 这一批预测正确的样本个数；acc 是张量，最后统一 .item()。
        acc+=(predicted==lbls).sum()
        count+=len(labels)
    # 返回整个 epoch 的平均损失与平均准确率（都是 Python float）。
    return total_loss.item()/count, acc.item()/count

# 在验证/测试集上评估模型，返回 (平均损失, 平均准确率)，不更新参数。
# 参数：net 模型；dataloader 验证集加载器；loss_fn 损失函数，默认 NLLLoss，与训练时保持一致。
def validate(net, dataloader,loss_fn=nn.NLLLoss()):
    # eval() 切换到评估模式（关闭 Dropout 等训练专用行为）；配合 no_grad() 既不保存计算图也不计算梯度，省内存更快。
    net.eval()
    count,acc,loss = 0,0,0
    with torch.no_grad():
        for features,labels in dataloader:
            # 同样把数据搬到 default_device，再前向计算得到输出。
            lbls = labels.to(default_device)
            out = net(features.to(default_device))
            # 累加损失（这里是张量，最后统一 .item()）；取每行最大值下标作为预测类别。
            loss += loss_fn(out,lbls) 
            pred = torch.max(out,1)[1]
            acc += (pred==lbls).sum()
            count += len(labels)
    # 返回平均值：平均损失和平均准确率。
    return loss.item()/count, acc.item()/count

# 完整训练流程：训练 epochs 轮，每轮结束后在测试集上验证并打印指标，最后返回历史记录字典。
# 参数：net 模型；train_loader/test_loader 训练与验证加载器；optimizer 可选外部优化器；lr 学习率（仅未传 optimizer 时使用）；
#       epochs 训练轮数；loss_fn 损失函数，默认 NLLLoss。
def train(net,train_loader,test_loader,optimizer=None,lr=0.01,epochs=10,loss_fn=nn.NLLLoss()):
    # 未传优化器时新建 Adam；传入（如 SGD）则整个训练过程共用同一个，动量状态不会每轮丢失。
    optimizer = optimizer or torch.optim.Adam(net.parameters(),lr=lr)
    # 用四个列表记录每轮指标，供后面 plot_results 画曲线。
    res = { 'train_loss' : [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for ep in range(epochs):
        # 一轮训练：返回训练集上的平均损失 tl 与平均准确率 ta。
        tl,ta = train_epoch(net,train_loader,optimizer=optimizer,lr=lr,loss_fn=loss_fn)
        # 一轮验证：返回验证集上的平均损失 vl 与平均准确率 va。
        vl,va = validate(net,test_loader,loss_fn=loss_fn)
        # 打印本轮指标：ep 从 0 开始编号，acc 越大越好，loss 越小越好。
        print(f"Epoch {ep:2}, Train acc={ta:.3f}, Val acc={va:.3f}, Train loss={tl:.3f}, Val loss={vl:.3f}")
        # 把本轮四个指标追加到历史字典，供画图或后续分析。
        res['train_loss'].append(tl)
        res['train_acc'].append(ta)
        res['val_loss'].append(vl)
        res['val_acc'].append(va)
    return res

# 面向大数据集/需要频繁打印进度的训练循环（08 课迁移学习用）：训练 epochs 轮，每 print_freq 个 minibatch 打印一次训练指标，
# 每轮结束在验证集上评估并打印验证准确率/损失。参数含义与 train 类似，但只打印不返回历史字典。
def train_long(net,train_loader,test_loader,epochs=5,lr=0.01,optimizer=None,loss_fn = nn.NLLLoss(),print_freq=10):
    # 未传优化器时新建 Adam；传入则复用外部优化器（例如只优化全连接层参数的 Adam）。
    optimizer = optimizer or torch.optim.Adam(net.parameters(),lr=lr)
    for epoch in range(epochs):
        # 每轮开始切到训练模式，并清零本轮累计量。
        net.train()
        total_loss,acc,count = 0,0,0
        # enumerate 同时得到批次下标 i 与数据；每批执行标准的“清零梯度→前向→损失→反向→更新”五步。
        for i, (features,labels) in enumerate(train_loader):
            lbls = labels.to(default_device)
            optimizer.zero_grad()
            out = net(features.to(default_device))
            loss = loss_fn(out,lbls)
            loss.backward()
            optimizer.step()
            # 累加损失（张量）和正确预测数，count 为已处理样本数。
            total_loss+=loss
            _,predicted = torch.max(out,1)
            acc+=(predicted==lbls).sum()
            count+=len(labels)
            # 每 print_freq 批打印一次到目前为止的平均训练准确率与平均训练损失，方便长时间训练时观察进度。
            if i%print_freq==0:
                print("Epoch {}, minibatch {}: train acc = {}, train loss = {}".format(epoch,i,acc.item()/count,total_loss.item()/count))
        # 本轮结束：在测试/验证集上评估，打印验证准确率 va 与验证损失 vl。
        vl,va = validate(net,test_loader,loss_fn)
        print("Epoch {} done, validation acc = {}, validation loss = {}".format(epoch,va,vl))


# 画训练历史曲线：左图是训练/验证准确率随 epoch 变化，右图是训练/验证损失。
# 参数 hist 是 train() 返回的字典，必须包含 train_acc、val_acc、train_loss、val_loss 四个键。
def plot_results(hist):
    # 建一个宽 15、高 5 的画布，再分为左右两个子图（121 表示 1 行 2 列第 1 个，122 是第 2 个）。
    plt.figure(figsize=(15,5))
    plt.subplot(121)
    # 画准确率：训练曲线与验证曲线叠加，legend 显示图例；若验证曲线远低于训练曲线说明可能过拟合。
    plt.plot(hist['train_acc'], label='Training acc')
    plt.plot(hist['val_acc'], label='Validation acc')
    plt.legend()
    plt.subplot(122)
    # 画损失：损失越小越好，观察两条曲线是否持续下降、是否出现验证损失回升。
    plt.plot(hist['train_loss'], label='Training loss')
    plt.plot(hist['val_loss'], label='Validation loss')
    plt.legend()

# 可视化一个 3×3 卷积核的滤波效果：上排是输入图像，下排是卷积后的特征图，最后一列显示卷积核权重。
# 参数 t 是 3×3 的卷积核权重；title 是总标题。依赖全局变量 data_train（由 load_mnist 设置）。
def plot_convolution(t,title=''):
    # 不需要梯度，只做演示性前向计算。
    with torch.no_grad():
        # 建一个 1 输入通道、1 输出通道、3×3 核的卷积层，再把它的权重拷贝成传入的 t。
        c = nn.Conv2d(kernel_size=(3,3),out_channels=1,in_channels=1)
        c.weight.copy_(t)
        # 2 行 6 列子图：每行前 5 列显示 5 张样本图/对应响应图，最后一列放卷积核本身。
        fig, ax = plt.subplots(2,6,figsize=(8,3))
        fig.suptitle(title,fontsize=16)
        for i in range(5):
            # data_train[i][0] 是第 i 张训练图，形状 (1,28,28)，im[0] 取掉通道维得到 (28,28) 灰度图。
            im = data_train[i][0]
            ax[0][i].imshow(im[0])
            # im.unsqueeze(0) 增加批次维得到 (1,1,28,28)，卷积输出 (1,1,26,26)，[0][0] 取成 (26,26) 响应图显示。
            ax[1][i].imshow(c(im.unsqueeze(0))[0][0])
            ax[0][i].axis('off')
            ax[1][i].axis('off')
        # 第一排最后一列显示卷积核权重 t 本身；第二排最后一列留空。
        ax[0,5].imshow(t)
        ax[0,5].axis('off')
        ax[1,5].axis('off')
        #plt.tight_layout()
        plt.show()
        
# 显示数据集前 n 个样本（默认 10 张）及其类别标题。
# 参数：dataset 形如 torchvision 数据集，dataset[i] 返回 (图像张量 (C,H,W), 标签整数)；
#       n 展示张数；classes 是类别名列表，用于把整数标签翻译成文字。
def display_dataset(dataset, n=10,classes=None):
    # 1 行 n 列子图，整张画布宽 15、高 3。
    fig,ax = plt.subplots(1,n,figsize=(15,3))
    # 统计这 n 张图里的最小/最大像素值，用于后面把不同归一化范围的数值映射回 [0,1] 以便正确显示颜色。
    mn = min([dataset[i][0].min() for i in range(n)])
    mx = max([dataset[i][0].max() for i in range(n)])
    for i in range(n):
        # 反归一化 (x-mn)/(mx-mn) 把像素压到 0~1；np.transpose(...,(1,2,0)) 把 (C,H,W) 变成 imshow 要求的 (H,W,C)。
        ax[i].imshow(np.transpose((dataset[i][0]-mn)/(mx-mn),(1,2,0)))
        ax[i].axis('off')
        if classes:
            # dataset[i][1] 是标签整数，classes[标签] 得到类别名作为子图标题。
            ax[i].set_title(classes[dataset[i][1]])


# 检查单个图片文件是否完整可读：真正打开并校验，返回 True 表示正常，False 表示损坏。
# 参数 fn 是图片文件路径。PIL 打开坏图或截断文件时可能抛异常，所以用 try/except 捕获并统一返回 False。
def check_image(fn):
    try:
        im = Image.open(fn)
        # verify() 会检查文件头与数据完整性，发现损坏会抛异常。
        im.verify()
        return True
    except Exception:
        return False
    
# 扫描某一路径通配符（如 'data/PetImages/Cat/*.jpg'）匹配的所有图片，逐个调用 check_image；
# 损坏的图片打印文件名后直接删除，避免后面加载数据集时报错中断。
def check_image_dir(path):
    for fn in glob.glob(path):
        if not check_image(fn):
            print("Corrupt image: {}".format(fn))
            os.remove(fn)


# 返回迁移学习常用的图像预处理流水线：先把图片缩放到 256，再中心裁剪 224×224，转张量，最后用 ImageNet 的均值和标准差归一化。
# 之所以用 mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225]，是因为预训练的 VGG/ResNet 就是这样训练输入的，必须保持一致。
def common_transform():
    std_normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
    # Compose 按顺序执行：Resize 保持比例缩放到短边 256 → CenterCrop 从中心裁出 224×224 → ToTensor 变成 (3,224,224) ∈ [0,1] → 标准化。
    trans = torchvision.transforms.Compose([
            torchvision.transforms.Resize(256),
            torchvision.transforms.CenterCrop(224),
            torchvision.transforms.ToTensor(), 
            std_normalize])
    return trans

# 加载 Kaggle Cats vs Dogs 猫狗图片数据集，清理坏图，按 ImageFolder 组织成带标签的数据集，并划分训练/测试子集。
# 返回值：(完整 dataset, trainloader, testloader)。注意：原代码里两个 DataLoader 都用了 trainset（教学示例，见下方说明）。
def load_cats_dogs_dataset():
    # 如果还没解压过，就把 data/kagglecatsanddogs_3367a.zip 解压到 data/，得到 data/PetImages/Cat 与 .../Dog 两个类别目录。
    if not os.path.exists('data/PetImages'):
        with zipfile.ZipFile('data/kagglecatsanddogs_3367a.zip', 'r') as zip_ref:
            zip_ref.extractall('data')

    # 两个类别目录各扫一遍，删掉损坏或非图片的样本，否则后面训练读取时会抛异常。
    check_image_dir('data/PetImages/Cat/*.jpg')
    check_image_dir('data/PetImages/Dog/*.jpg')

    # ImageFolder 依据子目录名（Cat=0、Dog=1）自动给每张图打标签，并对每张图套用 common_transform()。
    dataset = torchvision.datasets.ImageFolder('data/PetImages',transform=common_transform())
    # random_split 按 [20000, 剩余数量] 把整个数据集随机切成训练子集和测试子集（合计约 25000 张）。
    trainset, testset = torch.utils.data.random_split(dataset,[20000,len(dataset)-20000])
    # 训练加载器 batch_size=32；注意下一行 testloader 实际传的是 trainset（原课程代码如此），
    # 所以返回的 testloader 也是对训练子集的遍历——若想真正评估泛化，应把这里改成 testset。
    trainloader = torch.utils.data.DataLoader(trainset,batch_size=32)
    testloader = torch.utils.data.DataLoader(trainset,batch_size=32)
    return dataset, trainloader, testloader
