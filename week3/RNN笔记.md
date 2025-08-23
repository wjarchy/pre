# RNN循环神经网络入门
***
## 为什么需要RNN
#### Slot Filling
比如在订票系统中，输入“Arrive Taipei on November 2nd”这样一个序列，我们设置几个slot(槽位)，希望算法能够将关键词“Taipei”放入Destination这个slot，将"November"和"2nd"放入到达时间Time of Arrival这个slot，而“Arrive”和“on”不属于任何slot。那这个算法如何实现呢？

#### Slot Filling with FNN
可以用Feedforward Neural Network实现Slot Filling吗？可以，下面介绍这种FNN的输入和输出，但其存在问题。

输入是一个word（比如“Taipei”）并用vector来表示它；输出是1个probablity distribution，表示输入的word属于各个slot的概率。

如何用vector表示1个word呢？方法有很多。比如1-of-N Encoding(又名one-hot Encoding)，如下图所示。设定1个lexicon(词汇表)，那vector的size就和lexicon的size相同，vector中的每个维度对应lexicon中的word，vector中word对应的维度的值为1、其它维度的值为0。
![](images/2025-08-09-13-49-18.png)
如下图所示，只有1-of-N Encoding还不够，一些word不在lexicon中，对此我们需要在lexicon中添加1个"other"。除了1-of-N Encoding，还可以通过word hashing。可以用1个26×26×26的vector表示1个word，该vector中每个元素代表1个3字母序列。比如"apple"包括"app"、"ppl"、"ple"。
![](images/2025-08-09-13-50-14.png)
使用FNN实现Slot Filling时会存在一个问题：假如有2个句子“Arrive Taipei on November 2nd”和“Leave Taipei on November 2nd”，在处理这2个句子时FNN会先处理“arrive”和“leave”这2个词汇然后再处理“Taipei”。这时FNN没有办法区分出“Taipei”是出发地还是目的地，而我们希望算法在处理序列时是有“记忆力”的（即在处理“Taipei”时，它还记得“Leave”或“Arrive”），于是RNN诞生了。

## Recurrent Neural Network
如下图所示，将每1个隐藏层的输出保存在memory中，网络不仅考虑了input，还要考虑memory中的数据（merory中的数据是需要有初值的，比如0）。
![](images/2025-08-09-13-50-39.png)
因为RNN会考虑memory中存储的临时值，而不同输入产生的临时值不一定相同，所以改变输入序列中元素的顺序会导致最终输出结果的改变（Changing the sequence order will change the output）。
#### Slot Filling with RNN
![](images/2025-08-09-13-56-48.png)
如这个图所示，以“Arrive Taipei on November 2nd” 这个句子为例，将“Arrive”的vector x1
输入到RNN，隐藏层生成a1，根据a1生成y1，表示“arrive”属于每个slot的概率，其中a1会被存储到memory中；将“Taipei”的vector x2
输入到RNN，此时隐藏层同时考虑x2和memory中的a1
生成a2，根据a2生成y2，表示“Taipei”属于某个slot的概率，此时再把a2存到memory中；以此类推根据a2和x3生成a3进而得到y3
#### RNN的一些变体
##### Elman Network & Jordan Network
RNN也有不同的变形。Elman Network是把隐藏层的输出存到memory中，而Jordan Network是把输出层的输出保存到memory中。由于隐藏层没有明确的训练目标，而整个NN具有明确的目标，因此Jordan Network的表现会更好一些。
![](images/2025-08-09-14-07-49.png)
##### Bidirectional RNN
如下图所示，RNN可以是双向的。训练2个方向的RNN，1个从前往后读取序列，1个从后往前读取序列，然后使用2个RNN的隐藏层得到最后的输出层。这样的好处是，输出层的感受野更大，因为RNN在得到y(t+1)的时候，它不只看了从句首x1开始到x(t+1)的数据，还看了从句尾xn一直到x(t+1)的输入，这就相当于RNN是在看过整个句子之后才计算每个word属于哪个slot的概率。
![](images/2025-08-09-14-09-35.png)
***
##  如何训练RNN
#### RNN的损失函数
仍然以Slot Filling为例，如下图所示。
![](images/2025-08-09-14-13-05.png)
对于1个word，RNN输出1个one-hot编码的vector yi，求yi和对应label的交叉熵损失（Cross Entropy Loss），将多个word的loss求即为RNN的损失函数。需要注意的是不能打乱word的语序，要紧接着输入。
确定RNN的损失函数后，RNN的训练其实也是用的梯度下降。
#### RNN的Error Surface
RNN的Error Surface如下图所示，其中z轴代表loss，x轴和y轴代表两个参数w1和w2。可以看出，RNN的Error Surface在某些地方非常平坦，在某些地方又非常的陡峭。这样的Error Surface导致在训练RNN时loss剧烈变化。
![](images/2025-08-09-14-22-36.png)

问题出现的原因
既然RNN的Error Surface中有这么平滑的地方，那会不会是sigmoid激活函数造成的梯度消失呢？原因并不是sigmoid，如果是的话，那换成ReLU就可以，但把sigmoid换成ReLU之后，效果反而更差了。那到底为什么会有非常陡峭和非常平滑的地方呢？
![](images/2025-08-09-14-22-52.png)
从该例中可知，RNN的Error Surface中的“悬崖”出现的原因是，关于memory的参数
的作用随着时间增加不断增强，导致RNN出现梯度消失或梯度爆炸的问题。

处理方法
如何解决RNN梯度消失或梯度爆炸的问题？可以通过Clipping进行处理，Clipping的效果是使梯度不超过某个阈值，即当梯度即将超过某个阈值（比如15）时，就将梯度赋值为该阈值。

#### LSTM
有什么更好的方法可以解决RNN的Error Surface中的问题呢？LSTM就是使用最广泛的技巧，它可以“删除”Error Surface中比较平坦的部分，也就解决了梯度消失的问题，但它无法解决梯度爆炸的问题。正因如此，训练LSTM时需要将学习率调得特别小。

LSTM为什么可以解决RNN中梯度消失的问题呢，因为RNN和LSTM对memory的处理是不同的（LSTM有forget gate）。在RNN中，每个时间点memory中的旧值都会被新值覆盖，导致参数w对memory的影响每次都被清除，进而引发梯度消失。在LSTM中，每个时间点memory里的旧值会乘以f（g（f））再与新值相加，只有在forget gate被关闭时参数w对memory的影响才会被清除，在forget gate被打开时参数w对memory的影响就会通过累加得到保留，因此不会出现梯度消失的问题。
 