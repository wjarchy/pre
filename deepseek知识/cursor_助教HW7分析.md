# 详细解释问答模型代码
_Exported on 2025/9/21 at GMT+8 21:26:18 from Cursor (1.5.9)_

---

**User**

请为我详细的解释以下这个问答模型的所有代码，每一步，越详细越好

---

**Cursor**

我来为您详细解释这个问答模型的代码。首先让我读取并分析这个Jupyter notebook文件。


现在我来为您详细解释这个基于BERT的中文问答模型的每一部分代码：


## 1. 导入包和库 (Cell 7)

```python
import json
import numpy as np
import random
import torch
from torch.utils.data import DataLoader, Dataset 
from transformers import AdamW, BertForQuestionAnswering, BertTokenizerFast
from tqdm.auto import tqdm
```

**详细解释：**
- `json`: 用于读取JSON格式的数据文件
- `numpy`: 数值计算库，用于数组操作
- `random`: 随机数生成，用于设置随机种子
- `torch`: PyTorch深度学习框架
- `DataLoader, Dataset`: PyTorch的数据加载工具
- `AdamW`: 优化器，Adam的改进版本，对权重衰减有更好的处理
- `BertForQuestionAnswering`: Hugging Face提供的预训练BERT问答模型
- `BertTokenizerFast`: 快速版本的BERT分词器
- `tqdm`: 进度条显示库

**设备选择和随机种子设置：**
```python
device = "cuda" if torch.cuda.is_available() else "cpu"

def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
same_seeds(0)
```

这段代码确保实验的可重现性，通过设置所有随机数生成器的种子为0。


```python
import json
import numpy as np
import random
import torch
from torch.utils.data import DataLoader, Dataset 
from transformers import AdamW, BertForQuestionAnswering, BertTokenizerFast
from tqdm.auto import tqdm
```

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
same_seeds(0)
```

## 2. 数据加载和预处理 (Cell 12)

```python
def read_data(file):
    with open(file, 'r', encoding="utf-8") as reader:
        data = json.load(reader)
    return data["questions"], data["paragraphs"]

train_questions, train_paragraphs = read_data("hw7_train.json")
dev_questions, dev_paragraphs = read_data("hw7_dev.json")
test_questions, test_paragraphs = read_data("hw7_test.json")
```

**详细解释：**
- `read_data()` 函数读取JSON文件，返回问题和段落两个列表
- **数据结构：**
  - `questions`: 包含问答对信息的字典列表
    - `id`: 问题唯一标识符
    - `paragraph_id`: 对应段落的索引
    - `question_text`: 问题文本
    - `answer_text`: 答案文本
    - `answer_start`: 答案在段落中的起始字符位置
    - `answer_end`: 答案在段落中的结束字符位置
  - `paragraphs`: 段落文本的字符串列表

**数据规模：**
- 训练集：26,935个问答对
- 验证集：3,523个问答对  
- 测试集：3,492个问答对


```python
def read_data(file):
    with open(file, 'r', encoding="utf-8") as reader:
        data = json.load(reader)
    return data["questions"], data["paragraphs"]

train_questions, train_paragraphs = read_data("hw7_train.json")
dev_questions, dev_paragraphs = read_data("hw7_dev.json")
test_questions, test_paragraphs = read_data("hw7_test.json")
```

```python
def read_data(file):
    with open(file, 'r', encoding="utf-8") as reader:
        data = json.load(reader)
    return data["questions"], data["paragraphs"]

train_questions, train_paragraphs = read_data("hw7_train.json")
dev_questions, dev_paragraphs = read_data("hw7_dev.json")
test_questions, test_paragraphs = read_data("hw7_test.json")
```

## 3. 文本分词和编码 (Cell 14)

```python
train_questions_tokenized = tokenizer([train_question["question_text"] for train_question in train_questions], add_special_tokens=False)
dev_questions_tokenized = tokenizer([dev_question["question_text"] for dev_question in dev_questions], add_special_tokens=False)
test_questions_tokenized = tokenizer([test_question["question_text"] for test_question in test_questions], add_special_tokens=False) 

train_paragraphs_tokenized = tokenizer(train_paragraphs, add_special_tokens=False)
dev_paragraphs_tokenized = tokenizer(dev_paragraphs, add_special_tokens=False)
test_paragraphs_tokenized = tokenizer(test_paragraphs, add_special_tokens=False)
```

**详细解释：**
- **分词过程：** 将文本转换为模型可以理解的token ID序列
- **`add_special_tokens=False`：** 不添加特殊token（如[CLS]、[SEP]），因为这些会在后续的数据集类中手动添加
- **分词结果：** 每个文本被转换为包含以下信息的对象：
  - `ids`: token ID列表
  - `tokens`: 原始token文本列表
  - `char_to_token()`: 字符位置到token位置的映射函数

**为什么分别分词：**
- 问题和段落需要分别处理，因为它们在BERT输入中有不同的segment ID
- 便于后续在数据集中灵活组合和添加特殊token


```python
train_questions_tokenized = tokenizer([train_question["question_text"] for train_question in train_questions], add_special_tokens=False)
dev_questions_tokenized = tokenizer([dev_question["question_text"] for dev_question in dev_questions], add_special_tokens=False)
test_questions_tokenized = tokenizer([test_question["question_text"] for test_question in test_questions], add_special_tokens=False) 

train_paragraphs_tokenized = tokenizer(train_paragraphs, add_special_tokens=False)
dev_paragraphs_tokenized = tokenizer(dev_paragraphs, add_special_tokens=False)
test_paragraphs_tokenized = tokenizer(test_paragraphs, add_special_tokens=False)
```

```python
train_questions_tokenized = tokenizer([train_question["question_text"] for train_question in train_questions], add_special_tokens=False)
dev_questions_tokenized = tokenizer([dev_question["question_text"] for dev_question in dev_questions], add_special_tokens=False)
test_questions_tokenized = tokenizer([test_question["question_text"] for test_question in test_questions], add_special_tokens=False) 

train_paragraphs_tokenized = tokenizer(train_paragraphs, add_special_tokens=False)
dev_paragraphs_tokenized = tokenizer(dev_paragraphs, add_special_tokens=False)
test_paragraphs_tokenized = tokenizer(test_paragraphs, add_special_tokens=False)
```

## 4. 自定义数据集类 (Cell 16)

这是整个代码中最复杂的部分，让我详细解释：

### 4.1 类初始化
```python
class QA_Dataset(Dataset):
    def __init__(self, split, questions, tokenized_questions, tokenized_paragraphs):
        self.split = split
        self.questions = questions
        self.tokenized_questions = tokenized_questions
        self.tokenized_paragraphs = tokenized_paragraphs
        self.max_question_len = 40
        self.max_paragraph_len = 150
        self.doc_stride = 150  # 可调整的超参数
        self.max_seq_len = 1 + self.max_question_len + 1 + self.max_paragraph_len + 1
```

**参数说明：**
- `max_question_len = 40`: 问题最大长度限制
- `max_paragraph_len = 150`: 段落窗口最大长度
- `doc_stride = 150`: 滑动窗口步长（验证/测试时使用）
- `max_seq_len`: 总序列长度 = [CLS] + 问题 + [SEP] + 段落 + [SEP]

### 4.2 训练时的数据处理 (`__getitem__` 方法)

```python
if self.split == "train":
    # 将答案的字符位置转换为token位置
    answer_start_token = tokenized_paragraph.char_to_token(question["answer_start"])
    answer_end_token = tokenized_paragraph.char_to_token(question["answer_end"])

    # 计算包含答案的窗口
    mid = (answer_start_token + answer_end_token) // 2
    paragraph_start = max(0, min(mid - self.max_paragraph_len // 2, len(tokenized_paragraph) - self.max_paragraph_len))
    paragraph_end = paragraph_start + self.max_paragraph_len
```

**关键步骤：**
1. **位置转换：** 将答案在原始文本中的字符位置转换为token位置
2. **窗口选择：** 以答案为中心，选择一个固定长度的窗口
3. **边界处理：** 确保窗口不超出段落边界

```python
    # 构建输入序列
    input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102] 
    input_ids_paragraph = tokenized_paragraph.ids[paragraph_start : paragraph_end] + [102]

    # 调整答案位置到新窗口中的位置
    answer_start_token += len(input_ids_question) - paragraph_start
    answer_end_token += len(input_ids_question) - paragraph_start
```

**特殊token：**
- `101`: [CLS] token
- `102`: [SEP] token
- 答案位置需要重新计算，因为段落被截取了

### 4.3 验证/测试时的数据处理

```python
else:
    input_ids_list, token_type_ids_list, attention_mask_list = [], [], []
    
    # 使用滑动窗口处理长段落
    for i in range(0, len(tokenized_paragraph), self.doc_stride):
        input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102]
        input_ids_paragraph = tokenized_paragraph.ids[i : i + self.max_paragraph_len] + [102]
        
        input_ids, token_type_ids, attention_mask = self.padding(input_ids_question, input_ids_paragraph)
        
        input_ids_list.append(input_ids)
        token_type_ids_list.append(token_type_ids)
        attention_mask_list.append(attention_mask)
```

**滑动窗口策略：**
- 对于长段落，使用滑动窗口确保不丢失信息
- 每个窗口独立处理，最后选择最佳答案

### 4.4 填充函数 (`padding` 方法)

```python
def padding(self, input_ids_question, input_ids_paragraph):
    padding_len = self.max_seq_len - len(input_ids_question) - len(input_ids_paragraph)
    input_ids = input_ids_question + input_ids_paragraph + [0] * padding_len
    token_type_ids = [0] * len(input_ids_question) + [1] * len(input_ids_paragraph) + [0] * padding_len
    attention_mask = [1] * (len(input_ids_question) + len(input_ids_paragraph)) + [0] * padding_len
    
    return input_ids, token_type_ids, attention_mask
```

**三种输入类型：**
- `input_ids`: token ID序列，用0填充
- `token_type_ids`: segment ID，问题部分为0，段落部分为1
- `attention_mask`: 注意力掩码，有效token为1，填充token为0


```python
class QA_Dataset(Dataset):
    def __init__(self, split, questions, tokenized_questions, tokenized_paragraphs):
        self.split = split
        self.questions = questions
        self.tokenized_questions = tokenized_questions
        self.tokenized_paragraphs = tokenized_paragraphs
        self.max_question_len = 40
        self.max_paragraph_len = 150
        self.doc_stride = 150  # 可调整的超参数
        self.max_seq_len = 1 + self.max_question_len + 1 + self.max_paragraph_len + 1
```

```python
if self.split == "train":
    # 将答案的字符位置转换为token位置
    answer_start_token = tokenized_paragraph.char_to_token(question["answer_start"])
    answer_end_token = tokenized_paragraph.char_to_token(question["answer_end"])

    # 计算包含答案的窗口
    mid = (answer_start_token + answer_end_token) // 2
    paragraph_start = max(0, min(mid - self.max_paragraph_len // 2, len(tokenized_paragraph) - self.max_paragraph_len))
    paragraph_end = paragraph_start + self.max_paragraph_len
```

```python
    # 构建输入序列
    input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102] 
    input_ids_paragraph = tokenized_paragraph.ids[paragraph_start : paragraph_end] + [102]

    # 调整答案位置到新窗口中的位置
    answer_start_token += len(input_ids_question) - paragraph_start
    answer_end_token += len(input_ids_question) - paragraph_start
```

```python
else:
    input_ids_list, token_type_ids_list, attention_mask_list = [], [], []
    
    # 使用滑动窗口处理长段落
    for i in range(0, len(tokenized_paragraph), self.doc_stride):
        input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102]
        input_ids_paragraph = tokenized_paragraph.ids[i : i + self.max_paragraph_len] + [102]
        
        input_ids, token_type_ids, attention_mask = self.padding(input_ids_question, input_ids_paragraph)
        
        input_ids_list.append(input_ids)
        token_type_ids_list.append(token_type_ids)
        attention_mask_list.append(attention_mask)
```

```python
class QA_Dataset(Dataset):
    def __init__(self, split, questions, tokenized_questions, tokenized_paragraphs):
        self.split = split
        self.questions = questions
        self.tokenized_questions = tokenized_questions
        self.tokenized_paragraphs = tokenized_paragraphs
        self.max_question_len = 40
        self.max_paragraph_len = 150
        self.doc_stride = 150  # 可调整的超参数
        self.max_seq_len = 1 + self.max_question_len + 1 + self.max_paragraph_len + 1
```

```python
if self.split == "train":
    # 将答案的字符位置转换为token位置
    answer_start_token = tokenized_paragraph.char_to_token(question["answer_start"])
    answer_end_token = tokenized_paragraph.char_to_token(question["answer_end"])

    # 计算包含答案的窗口
    mid = (answer_start_token + answer_end_token) // 2
    paragraph_start = max(0, min(mid - self.max_paragraph_len // 2, len(tokenized_paragraph) - self.max_paragraph_len))
    paragraph_end = paragraph_start + self.max_paragraph_len
```

```python
    # 构建输入序列
    input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102] 
    input_ids_paragraph = tokenized_paragraph.ids[paragraph_start : paragraph_end] + [102]

    # 调整答案位置到新窗口中的位置
    answer_start_token += len(input_ids_question) - paragraph_start
    answer_end_token += len(input_ids_question) - paragraph_start
```

```python
else:
    input_ids_list, token_type_ids_list, attention_mask_list = [], [], []
    
    # 使用滑动窗口处理长段落
    for i in range(0, len(tokenized_paragraph), self.doc_stride):
        input_ids_question = [101] + tokenized_question.ids[:self.max_question_len] + [102]
        input_ids_paragraph = tokenized_paragraph.ids[i : i + self.max_paragraph_len] + [102]
        
        input_ids, token_type_ids, attention_mask = self.padding(input_ids_question, input_ids_paragraph)
        
        input_ids_list.append(input_ids)
        token_type_ids_list.append(token_type_ids)
        attention_mask_list.append(attention_mask)
```

```python
def padding(self, input_ids_question, input_ids_paragraph):
    padding_len = self.max_seq_len - len(input_ids_question) - len(input_ids_paragraph)
    input_ids = input_ids_question + input_ids_paragraph + [0] * padding_len
    token_type_ids = [0] * len(input_ids_question) + [1] * len(input_ids_paragraph) + [0] * padding_len
    attention_mask = [1] * (len(input_ids_question) + len(input_ids_paragraph)) + [0] * padding_len
    
    return input_ids, token_type_ids, attention_mask
```

## 5. BERT模型加载和配置 (Cell 10)

```python
model = BertForQuestionAnswering.from_pretrained("bert-base-chinese").to(device)
tokenizer = BertTokenizerFast.from_pretrained("bert-base-chinese")
```

**详细解释：**
- **`BertForQuestionAnswering`**: Hugging Face提供的预训练中文BERT问答模型
- **模型结构：**
  - 基础BERT编码器（12层Transformer）
  - 两个线性分类头：
    - 起始位置分类器
    - 结束位置分类器
- **`BertTokenizerFast`**: 快速版本的分词器，支持批量处理
- **预训练权重：** 使用在中文语料上预训练的权重

**模型输出：**
- `start_logits`: 每个token作为答案起始位置的概率
- `end_logits`: 每个token作为答案结束位置的概率
- `loss`: 训练时的损失值（当提供真实标签时）


```python
model = BertForQuestionAnswering.from_pretrained("bert-base-chinese").to(device)
tokenizer = BertTokenizerFast.from_pretrained("bert-base-chinese")
```

```python
model = BertForQuestionAnswering.from_pretrained("bert-base-chinese").to(device)
tokenizer = BertTokenizerFast.from_pretrained("bert-base-chinese")
```

## 6. 训练循环和优化过程 (Cell 20)

### 6.1 训练配置
```python
num_epoch = 1 
validation = True
logging_step = 100
learning_rate = 1e-4
optimizer = AdamW(model.parameters(), lr=learning_rate)
```

**超参数说明：**
- `num_epoch = 1`: 训练轮数（通常需要更多轮数）
- `learning_rate = 1e-4`: 学习率，BERT微调的常用值
- `AdamW`: 优化器，对权重衰减有更好的处理

### 6.2 训练循环
```python
for epoch in range(num_epoch):
    step = 1
    train_loss = train_acc = 0
    
    for data in tqdm(train_loader):	
        # 将数据移动到GPU
        data = [i.to(device) for i in data]
        
        # 前向传播
        output = model(input_ids=data[0], token_type_ids=data[1], attention_mask=data[2], 
                      start_positions=data[3], end_positions=data[4])

        # 计算准确率
        start_index = torch.argmax(output.start_logits, dim=1)
        end_index = torch.argmax(output.end_logits, dim=1)
        train_acc += ((start_index == data[3]) & (end_index == data[4])).float().mean()
        train_loss += output.loss
        
        # 反向传播
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step += 1
```

**训练步骤详解：**
1. **数据加载：** 将批次数据移动到GPU
2. **前向传播：** 模型计算起始和结束位置的logits
3. **损失计算：** 模型自动计算交叉熵损失
4. **准确率计算：** 比较预测位置和真实位置
5. **反向传播：** 计算梯度并更新参数

### 6.3 验证过程
```python
if validation:
    print("Evaluating Dev Set ...")
    model.eval()
    with torch.no_grad():
        dev_acc = 0
        for i, data in enumerate(tqdm(dev_loader)):
            output = model(input_ids=data[0].squeeze().to(device), 
                          token_type_ids=data[1].squeeze().to(device),
                          attention_mask=data[2].squeeze().to(device))
            # 文本级别的准确率
            dev_acc += evaluate(data, output) == dev_questions[i]["answer_text"]
        print(f"Validation | Epoch {epoch + 1} | acc = {dev_acc / len(dev_loader):.3f}")
    model.train()
```

**验证特点：**
- 使用`torch.no_grad()`禁用梯度计算
- 文本级别准确率：比较预测答案和真实答案的文本


```python
num_epoch = 1 
validation = True
logging_step = 100
learning_rate = 1e-4
optimizer = AdamW(model.parameters(), lr=learning_rate)
```

```python
for epoch in range(num_epoch):
    step = 1
    train_loss = train_acc = 0
    
    for data in tqdm(train_loader):	
        # 将数据移动到GPU
        data = [i.to(device) for i in data]
        
        # 前向传播
        output = model(input_ids=data[0], token_type_ids=data[1], attention_mask=data[2], 
                      start_positions=data[3], end_positions=data[4])

        # 计算准确率
        start_index = torch.argmax(output.start_logits, dim=1)
        end_index = torch.argmax(output.end_logits, dim=1)
        train_acc += ((start_index == data[3]) & (end_index == data[4])).float().mean()
        train_loss += output.loss
        
        # 反向传播
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step += 1
```

```python
if validation:
    print("Evaluating Dev Set ...")
    model.eval()
    with torch.no_grad():
        dev_acc = 0
        for i, data in enumerate(tqdm(dev_loader)):
            output = model(input_ids=data[0].squeeze().to(device), 
                          token_type_ids=data[1].squeeze().to(device),
                          attention_mask=data[2].squeeze().to(device))
            # 文本级别的准确率
            dev_acc += evaluate(data, output) == dev_questions[i]["answer_text"]
        print(f"Validation | Epoch {epoch + 1} | acc = {dev_acc / len(dev_loader):.3f}")
    model.train()
```

```python
num_epoch = 1 
validation = True
logging_step = 100
learning_rate = 1e-4
optimizer = AdamW(model.parameters(), lr=learning_rate)
```

```python
for epoch in range(num_epoch):
    step = 1
    train_loss = train_acc = 0
    
    for data in tqdm(train_loader):	
        # 将数据移动到GPU
        data = [i.to(device) for i in data]
        
        # 前向传播
        output = model(input_ids=data[0], token_type_ids=data[1], attention_mask=data[2], 
                      start_positions=data[3], end_positions=data[4])

        # 计算准确率
        start_index = torch.argmax(output.start_logits, dim=1)
        end_index = torch.argmax(output.end_logits, dim=1)
        train_acc += ((start_index == data[3]) & (end_index == data[4])).float().mean()
        train_loss += output.loss
        
        # 反向传播
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step += 1
```

```python
if validation:
    print("Evaluating Dev Set ...")
    model.eval()
    with torch.no_grad():
        dev_acc = 0
        for i, data in enumerate(tqdm(dev_loader)):
            output = model(input_ids=data[0].squeeze().to(device), 
                          token_type_ids=data[1].squeeze().to(device),
                          attention_mask=data[2].squeeze().to(device))
            # 文本级别的准确率
            dev_acc += evaluate(data, output) == dev_questions[i]["answer_text"]
        print(f"Validation | Epoch {epoch + 1} | acc = {dev_acc / len(dev_loader):.3f}")
    model.train()
```

## 7. 评估函数和推理过程 (Cell 18, 22)

### 7.1 评估函数 (`evaluate` 方法)
```python
def evaluate(data, output):
    answer = ''
    max_prob = float('-inf')
    num_of_windows = data[0].shape[1]
    
    for k in range(num_of_windows):
        # 获取每个窗口的最佳起始和结束位置
        start_prob, start_index = torch.max(output.start_logits[k], dim=0)
        end_prob, end_index = torch.max(output.end_logits[k], dim=0)
        
        # 计算答案概率
        prob = start_prob + end_prob
        
        # 选择概率最高的窗口
        if prob > max_prob:
            max_prob = prob
            answer = tokenizer.decode(data[0][0][k][start_index : end_index + 1])
    
    # 移除空格
    return answer.replace(' ','')
```

**评估逻辑详解：**
1. **多窗口处理：** 对于长段落，可能有多个滑动窗口
2. **概率计算：** 将起始和结束位置的logits相加作为答案概率
3. **最佳选择：** 选择概率最高的窗口作为最终答案
4. **文本解码：** 将token ID转换回文本
5. **后处理：** 移除分词产生的空格

### 7.2 测试和结果保存 (Cell 22)
```python
print("Evaluating Test Set ...")
result = []

model.eval()
with torch.no_grad():
    for data in tqdm(test_loader):
        output = model(input_ids=data[0].squeeze(dim=0).to(device), 
                      token_type_ids=data[1].squeeze(dim=0).to(device),
                      attention_mask=data[2].squeeze(dim=0).to(device))
        result.append(evaluate(data, output))

# 保存结果到CSV文件
result_file = "result.csv"
with open(result_file, 'w') as f:	
    f.write("ID,Answer\n")
    for i, test_question in enumerate(test_questions):
        f.write(f"{test_question['id']},{result[i].replace(',','')}\n")
```

**测试流程：**
1. **模型推理：** 对测试集进行预测
2. **结果收集：** 收集所有预测答案
3. **格式转换：** 将结果保存为Kaggle竞赛要求的CSV格式
4. **后处理：** 移除答案中的逗号，避免CSV格式冲突


```python
def evaluate(data, output):
    answer = ''
    max_prob = float('-inf')
    num_of_windows = data[0].shape[1]
    
    for k in range(num_of_windows):
        # 获取每个窗口的最佳起始和结束位置
        start_prob, start_index = torch.max(output.start_logits[k], dim=0)
        end_prob, end_index = torch.max(output.end_logits[k], dim=0)
        
        # 计算答案概率
        prob = start_prob + end_prob
        
        # 选择概率最高的窗口
        if prob > max_prob:
            max_prob = prob
            answer = tokenizer.decode(data[0][0][k][start_index : end_index + 1])
    
    # 移除空格
    return answer.replace(' ','')
```

```python
print("Evaluating Test Set ...")
result = []

model.eval()
with torch.no_grad():
    for data in tqdm(test_loader):
        output = model(input_ids=data[0].squeeze(dim=0).to(device), 
                      token_type_ids=data[1].squeeze(dim=0).to(device),
                      attention_mask=data[2].squeeze(dim=0).to(device))
        result.append(evaluate(data, output))

# 保存结果到CSV文件
result_file = "result.csv"
with open(result_file, 'w') as f:	
    f.write("ID,Answer\n")
    for i, test_question in enumerate(test_questions):
        f.write(f"{test_question['id']},{result[i].replace(',','')}\n")
```

```python
def evaluate(data, output):
    answer = ''
    max_prob = float('-inf')
    num_of_windows = data[0].shape[1]
    
    for k in range(num_of_windows):
        # 获取每个窗口的最佳起始和结束位置
        start_prob, start_index = torch.max(output.start_logits[k], dim=0)
        end_prob, end_index = torch.max(output.end_logits[k], dim=0)
        
        # 计算答案概率
        prob = start_prob + end_prob
        
        # 选择概率最高的窗口
        if prob > max_prob:
            max_prob = prob
            answer = tokenizer.decode(data[0][0][k][start_index : end_index + 1])
    
    # 移除空格
    return answer.replace(' ','')
```

```python
print("Evaluating Test Set ...")
result = []

model.eval()
with torch.no_grad():
    for data in tqdm(test_loader):
        output = model(input_ids=data[0].squeeze(dim=0).to(device), 
                      token_type_ids=data[1].squeeze(dim=0).to(device),
                      attention_mask=data[2].squeeze(dim=0).to(device))
        result.append(evaluate(data, output))

# 保存结果到CSV文件
result_file = "result.csv"
with open(result_file, 'w') as f:	
    f.write("ID,Answer\n")
    for i, test_question in enumerate(test_questions):
        f.write(f"{test_question['id']},{result[i].replace(',','')}\n")
```

## 8. 混合精度训练 (Cell 8)

```python
fp16_training = False

if fp16_training:
    !pip install accelerate==0.2.0
    from accelerate import Accelerator
    accelerator = Accelerator(fp16=True)
    device = accelerator.device
```

**混合精度训练说明：**
- **目的：** 使用半精度浮点数（FP16）减少显存使用，加速训练
- **Accelerator：** Hugging Face提供的训练加速库
- **优势：** 在Tesla T4等GPU上可以显著提升训练速度

## 9. 关键改进点和TODO项

代码中标记了几个可以改进的地方：

### 9.1 超参数调整
- **`doc_stride`**: 滑动窗口步长，影响长文本处理效果
- **学习率衰减**: 可以添加线性学习率衰减策略

### 9.2 预处理改进
- 在训练时防止模型学习不应该学习的内容
- 可能需要更好的数据增强策略

### 9.3 后处理改进
- 评估函数中可能存在bug
- 可以改进答案选择策略

## 总结

这个问答模型的核心思想是：

1. **输入格式**: [CLS] + 问题 + [SEP] + 段落 + [SEP]
2. **输出**: 段落中答案的起始和结束位置
3. **训练目标**: 最小化预测位置与真实位置的交叉熵损失
4. **推理策略**: 选择概率最高的起始-结束位置对作为答案

整个流程体现了现代NLP中预训练-微调范式的典型应用，通过在大规模语料上预训练的BERT模型，在特定任务上进行微调，实现了良好的问答效果。

```python
fp16_training = False

if fp16_training:
    !pip install accelerate==0.2.0
    from accelerate import Accelerator
    accelerator = Accelerator(fp16=True)
    device = accelerator.device
```

```python
fp16_training = False

if fp16_training:
    !pip install accelerate==0.2.0
    from accelerate import Accelerator
    accelerator = Accelerator(fp16=True)
    device = accelerator.device
```

