# Transformer
***
### Seq2seq模型应用（序列到序列模型）
Seq2seq模型通常被用于NLP（自然语言处理）问题上，具体的应用场景的话像是语音识别，语音生成，语音翻译 (speech translation)，聊天机器人 (Chat-bot)，等等。
Seq2seq 还可以用于解决 Question Answering (QA) 任务。其实很多问题都可以转化成 QA 来解决，例如：translation, sentiment analysis, abstract，等等。如下图所示，把目标当作 Answer，文本数据当作 Context，Context 和 Answer 之间通过 Question 联系起来，就可以转换成一个 Question Answering 任务。而 QA 可以用 Seq2seq 解决。
![](images/2025-08-10-11-37-26.png)
如此说来，大部分的 NLP 任务都可以用 Seq2seq 模型来解决。看到这里，你可能会想起，在讲 CNN（卷积神经网络）时介绍过，虽然 Fully Connected Network 是全能型选手，可以解决各式各样的问题，但是在图像处理上，它没有专门针对图像特性优化的 CNN 性能好。Seq2seq 也是类似的情况，虽然它可以解决各种 NLP 任务，但在某个特定的语音或文本处理任务上，它的表现不如专门为任务设计的模型好。
**除了这些任务外，Seq2seq模型还有些别的应用场景**
1. **Seq2seq for Syntactic Parsing**: 如下图所示，把 Syntactic Parsing（语法分析）的结果 parsing tree 组成 sequence 的形式，也可以用 seq2seq 做。
   ![](images/2025-08-10-11-42-37.png)
2. **Seq2seq for Multi-label Classification**: 虽然 Multi-label Classification和 Multi-class Classification 都是输出有多个类别 (class) 可选，但是它们不一样。Multi-class：一个输入只输出一个类别。Multi-label：一个输入可以输出多个类别。如果你整理过如印象笔记之类的云笔记，可能有这样的体会：按类别设置了多个笔记本，比如：“学习”，“生活”，等。一条笔记只能归类放在其中的一个笔记本中（这就是 Multi-class ）。但是，你可以给这条笔记打上多个不同的标签 （这就是 Multi-label ）。Seq2seq 模型由机器决定输出 sequence 长度。Multi-label Classification 任务中输出 labels 个数是不确定的，因此可以应用 Seq2seq 模型。
![](images/2025-08-10-11-43-16.png)
1. **Seq2seq for Object Detection**: 物体识别，模型的输出是 class 和 bounding box 。与本节课的transformer类似。 

下面，我们来简单介绍一下seq2seq模型如何运作
### Seq2seq 模型
简单来说，Seq2seq 就是一个 Encoder-Decoder 结构，如下图所示。Seq2seq 模型很早就有，比如 2014 年论文 “Sequence to Sequence Learning with Neural Networks” 中就用 Seq2seq 来做机器翻译任务。现在最知名的 Seq2seq 模型是 Transformer。
![](images/2025-08-10-11-50-27.png)
下面，我们来详细了解seq2seq模型的原理
##### 1.Encoder
本节课以 Transformer 为例讲解，但其实 Encoder 的单元用 RNN 或 CNN 也可以。如下图所示，在 Transformer 的 Encoder 部分，有 N 个 Blocks，每个 Block 都是由 Self-attention（图中“Multi-Head Attention” 单元）和 Fully Connected Layer（图中 “Feed Forward” 单元）组成。
![](images/2025-08-10-11-52-32.png)
为什么在 Self-attention 和 Fully Connected Layer 之后都有一个 “Add&Norm” 单元？

如下图所示，Add 就是加上输入向量自身，这个结构叫做 residual ，是一个常用的网络结构设计。因为要加上输入 vector，所以输入输出 vector 维度应保持一致，transformer 论文中把每一层输出 vector 的维度都设为 512。Norm 做的是 Layer Normalization，与前一课介绍的 Batch Normalization 不同。Batch Normalization 在不同 samples 的相同维度上求均值方差，每个维度都有对应的均值方差。Layer Normalization 在同一 sample 的所有维度上求均值方差，如下图所示。
![](images/2025-08-10-11-54-22.png)
为什么这里用 Layer Normalization 而不是 Batch Normalization？
Batch Normalization 是对一个 batch 的 sequences，在 vector 的维度上求均值方差后做 Normalization。 对于 Self-attention， 不同的输入 sequences ，长度不同。当输入 sequence 长度变化大时，不同 batch 求得的均值方差抖动大。此外，如果测试时遇到一个很长的 sequence（超过训练集中的任何 sequence 长度），使用训练时得到的均值方差可能效果不好。而 Layer Normalization 是在每个 sample 上做，不受 sequence 长度变化的影响，所以这里用的是 Layer Normalization。
BERT 使用的是和 Transformer encoder 相同的网络结构。


##### 2.Decoder
有两种结构，Autoregressive (AT) 和 Non-autoregressive (NAT)，区别在于输入的不同。先来看看 Transformer 架构中使用的 AT 结构。
**AT (Autoregressive)**
Autoregressive 是什么意思呢？就是指前一时刻的输出，作为下一时刻的输入。如下图所示，起始时要输入一个特别的 Token（图中的“Start”），告诉 decoder：一个新的 sequence 开始了！这个 Token 经过 Decoder，输出一个 vector，里面是各类别的概率，从中选出最大概率对应的类别，如图示例子的“机”字，作为输出。“机” 字对应的变量又作为第二个输入，经过 Decoder 得到第二个输出：“器”，依此类推。
![](images/2025-08-10-12-03-15.png)
再来看看 decoder 的内部结构。先把 decoder 和 encoder 放在一起对比看看，如下图所示，除去灰色方框遮住的部分，decoder 和 encoder 非常相似。那么，什么是 Masked Multi-Head Attention呢？
![](images/2025-08-10-12-04-40.png)
Self-attention 中，每个输入 vector 的 query 会和 sequence 上每个 vector 的 (key, value) 做运算。与之不同的是，在 Masked Self-attention 中，输入 vector 的 query 只与它之前 vectors 的 (key, value) 做运算。如下图所示，计算 
a2的输出b2时，q2只和（k1，v1），（k2，v2）运算，而不考虑之后的 （k3，k4）。
![](images/2025-08-10-12-25-10.png)
为什么要这样呢？在 transformer decoder 中，前一个的输出又作为后一个输入。因此，ai是一个一个输入的，其实这也是我们说话、写字的顺序。计算a2的输出b2时，输入只有a1 和 a2，而a3 a4还没出现呢，自然不会参与计算。

masked 的操作是在 attention score α进入 SoftMax 做归一化之前，如下图所示，ai之后的 vector 对应的α赋值为负无穷，这样归一化后对应的α'很小，自然就不起作用了。
![](images/2025-08-10-12-27-48.png)
你可能发现图中还有一个 Scale 单元，它的作用就是把α缩小一点 (假设 query 和 key 的维度是d，这里的操作就是 α/(d^(1/2)))。当d（也就是q,k的维度）比较大时，q·k 得到的较大值就会更大，经过 Softmax 时就会更趋近 1，而较小值更趋近 0。也就是说，SoftMax 的输出会分布在两端（0 和 1），这是一个稳定态，导致 gradient 小，训练不起来。因此，要做一个 Scale 操作。

但是，这样有一个问题：机器不知道什么时候停止，就像词语接龙一样，可以一直输出。解决办法：加入 Stop Token。输入最后一个字符时，输出 “END”，此时机器就知道输出 sequence 完成了。

**NAT (Non-autoregressive)**
下图所示分别为 AT (autoregressive) 与 NAT (Non-autoregressive) 的结构示意图。可以看到，与 AT 不同的是，NAT 并不使用之前时刻的输出，而是一次输入一组 special token。那么，输入多长合适呢？有多种方法。比如，一种方法是把 encoder 的输出送入一个 Classifier，预测 decoder 输出 sequence 长度，进而也输入相同长度的 special token。另一种方法如下图所示，输入一个很长的 sequence，看输出什么时候出现 stop token，截取其之前的 sequence 作为输出。
![](images/2025-08-10-12-32-16.png)
这两者各有利弊：AT 一次输出一个 vector（因为上一个输出又作为下一个输入），无法并行处理。而 NAT 可以并行处理。NAT 是在 transformer 提出 self-attention 之后才出现的。为什么呢？上一节课提到，RNN 也是对 vector 一个一个地处理，没办法做并行。self-attention 才是并行处理，一次处理一个 sequence。

此外，NAT 可以调节输出 sequence 长度。比如在语音合成 (TTS) 任务中，按前面提到的方法一，把 encoder 的输出送入一个 Classifier，预测 decoder 输出 sequence 长度。通过改变这个 Classifier 预测的长度，可以调整生成语音的语速。例如，设置输出 sequence 长度 x2，语速就可以慢一倍。

##### 3. cross attention
此时，我们来看刚才灰色方块遮住的部分：Cross attention，也就是下图中红色方框部分。它计算的是 encoder 的输出与当前 vector 的 cross attention 。
![](images/2025-08-10-12-34-35.png)
具体操作为：用 decoder 中 self attention 层的输出 vector 生成q，与由 encoder 最后一层输出 sequence 产生的（k，v）做运算，如下图所示：
![](images/2025-08-10-12-35-43.png)
### training
如下图所示，decoder 的输出 (output) 是一个概率分布，label 是 one-hot vector，优化的目标就是使 label 与 decoder output 之间的 cross entropy 最小。这其实是一个分类问题。
![](images/2025-08-10-12-39-40.png)
前面介绍，decoder 中，前一个输出又作为下一个输入。使用 Teacher Forcing 方法，decoder 输入用的是 ground truth value。
**训练小技巧**
1. Copy Mechnism
   有些情况，不需要对输入做改动，比如翻译人名地名，聊天机器人(chat-bot)，摘要 (summarization) 等，可以直接复制一部分输入内容。
2. Guided Attention
   Guided Attention 是让 attention 的计算按照一定顺序来进行。比如在做语音合成时，attention 的计算应该从左向右推进，如下图中前三幅图所示。如果 attention 的计算时顺序错乱，如下图中后三幅图所示，那就说明出了错误。具体方法：Monotonic Attention, Location-aware attention。
   ![](images/2025-08-10-12-41-52.png)
3. Beam Search
   这其实是一个最优路径的问题。前面介绍，decoder 每次输出一个变量，假设输出词汇库只有 A, B 两个词汇。每一次都选择最大概率的作为输出，如下图中红色路径所示，这就是 Greedy Decoding。同时，decoder 的每个输出又是下一时刻输入，如果我们从整个 sequence 的角度考虑，可能第一次不选最大概率，后面的输出概率（把握）都很大，整体更佳，如下图中绿色路径所示。
   ![](images/2025-08-10-12-42-35.png)
   怎么找到最好的路径（图中绿色路径）？穷尽所有选择（路径）吗？这不现实，运算量太大。一个优化方法就是 Beam Search，比如每次存前两个概率大的输出，下一步把这两种输出各走一遍，依此类推，一直到最后。
    
    但是，用 Beam Search 找到分数最高的路径，就一定是最好的吗？比如下图所示文本生成的例子，使用 Beam Search，后面一直在重复同一个句子。而 Pure Sampling 生成的文本至少看起来还正常。
    ![](images/2025-08-10-12-43-06.png)
    对于有明确答案的任务，比如语音识别，beam search 方法表现好。对于有些创造型任务，比如文本生成，decoder 是需要一些随机性 (randomness) 。
4. Optimizing Evaluation Metrics
   在 homework 中，train 使用 cross entropy loss 做 criterion，要使 output 和 label 在对应 vector 上 cross-entropy 最小。而评估模型用的是 BLEU score, 是在两个 sequence 上运算，如下图所示。因此，validation 挑选模型时也用 BLEU score 作为衡量标准。
   那么， train 直接就用 BLEU score 做 criterion 岂不更好？

   问题就在于：BLEU score 没办法微分，不知道要怎么做 gradient descent。实在要做：Reinforcement Learning(RL)。
5. exposure bias
   训练时 Decoder 看的都是正确的输入值（ Ground Truth ）。测试时如果有一个输出有错误，可能导致后面都出错。

   解决办法：训练时 decoder 加入一点错误的输入，让机器“见识” 错误的情况，这就是 Scheduling sampling。
***
## 总结
本节课学习了自然语言处理常用的模型seq2seq，学习了典型的transformer模型，大致理解了其内部工作原理。