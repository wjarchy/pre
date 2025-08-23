# Batch Normalization
***
本节我们继续来学习一种training中用到的小技巧——Batch Normalization
为什么需要Batch Normalization？
回顾我们之前学习过的一种情况
![](images/2025-08-09-19-54-53.png)
两个参数的 loss 曲线大不相同，一个陡峭，一个平缓。这样训练时不好设置 learning rate，很难到达 loss 最低点。前面的课程中介绍了 adaptive learning rate 的解决方法，根据不同参数 gradient 的不同，相应地调整 learning rate。
这个问题其实也可以通过改变 landscape of error surface 来解决。首先分析一下，为什么会产生这样的 error surface，这样就知道要怎么调整了。
如上图中所示，w1和w2的 loss 曲线之所以相差很大，是因为其输入x1和x2的取值量级相差很大。如果w1、w2做相同的变化，x1的取值小，引起y的变化小，进而对loss的影响也小，因此w1方向的 gradient 就小。而w2的取值比w1大了两个数量级，引起y的变化大。相应地，w2方向的 gradient 就大。

通过这个分析，我们发现，要让w1和w2方向的 gradient 相近（如上图右所示），就应该使其对应的输入 x1和x2的取值在同一范围内。相应的方法就是 feature normalization。

本文介绍 feature normalization 的一种方法。具体操作为：假设x1、x2、x3....xr表示一组输入 samples，把它们在每个维度 (feature) 上减去相应的均值 (mean)，除以对应的方差 (variance)，如下图中公式所示。做完 normalization 之后，输入 samples 每个维度上的均值都是 0，方差是 1。
![](images/2025-08-09-20-03-38.png)
![](images/2025-08-09-20-13-10.png)
在什么位置做 Normalization 呢？

一般来说，在 activation function 之前（对zi做）或之后（对ai做）都可以。不过，如果 activation function 是 Sigmoid，因为Sigmoid function 在取值范围 [0,1] 的 gradient 较大，因此对zi做 normalization 更好。

对zi做了 normalization 之后，有一个有趣的现象：本来各条数据（各个sample ）之间是互不影响的。例如z1的变化只影响a1。但是做 normalization 要在全部数据 (samples) 上求均值和方差，如下图所示，z1的变化会通过 u，σ影响z2 z3，进而影响到a2 a3。
![](images/2025-08-09-20-19-23.png)
也就是说，以前是一次只需要考虑一个 sample ，输入到 deep neural network 得到一个 output。做 Normalization 会使得 samples 之间互相有影响，因此现在一次需要考虑一批 samples，输入一个大的 deep neural network，得到一批 outputs。

实际中全部训练集的数据量很大，做 Normalization 时就考虑一个 batch 的 samples，因此称为 Batch Normalization。注意：batch size 很小，比如说等于 1 时，求不了均值和方差，没有意义。Batch Normalization 适用于 batch size 大的时候。

把输入 samples 的各个维度都调整成均值为 0，方差为 1的分布，有时可能不好解决问题，此时可以做一点改变。如下图右上角的公式所示。注意： γ和β的值通过学习得到，也就是根据模型和数据的情况调整。γ初始设为全 1 向量，β初始设为全 0 向量。
 ![](images/2025-08-09-20-20-25.png)
Batch Normalization 虽好，但是在 testing 时就遇到了问题。testing 或者实际部署时，数据都是实时处理，不可能每次等到满一个 batch 才处理。

怎么办呢？

训练时，每处理一个 batch，就按下图所示公式，更新均值u的moving average，σ也是类似操作。训练结束后，把得到u的moving average和σ的moving average用作 testing data 的均值和方差。
![](images/2025-08-09-20-26-27.png)
***
## 总结
本节课学习了我们在训练过程中为了减少训练难度而采用的一种小技巧——batch normalization，通过这种技巧，可以有效避免一个参数梯度大而另一个梯度小，从而造成训练困难的情况。


