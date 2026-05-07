from transformers import BertTokenizer, BertModel
import torch

# 指定本地模型目录的完整路径
model_name = "D:\\PycharmProject\\bert-base-uncased"

# 从本地加载分词器和模型
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)

# 将模型移动到GPU（如果可用）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# 测试
text = "Hello, how are you?"
inputs = tokenizer(text, return_tensors='pt').to(device)
outputs = model(**inputs)
print(outputs.last_hidden_state.shape)