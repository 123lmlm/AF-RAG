import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
# 添加项目根目录到Python路径
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 从DataSet中导入keyword_extractor模块
from DataSet.DSllm import extract_keywords

# 加载预训练的BAAI/bge-large-zh-v1.5模型和分词器
from transformers import AutoTokenizer, AutoModel

# 设置镜像源
# 本地路径，使用绝对路径
model_name = os.path.abspath("D:\\PycharmProject\\bge-large-zh-v1.5")

# 加载本地的模型和分词器
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embedding(text):
    # 对文本进行分词和编码
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    # 获取模型的输出
    outputs = model(**inputs)
    # 取[CLS]向量作为句子的向量表示
    cls_vector = outputs.last_hidden_state[:, 0, :].detach().numpy()
    return cls_vector


def fuse_keywords_and_query(user_input, alpha=0.5):
    # 调用提取关键词的函数
    DEEPSEEK_API_KEY = "sk-cca11c81f8cf44618997ef2e9f9ec2b1"
    keywords = extract_keywords(user_input, DEEPSEEK_API_KEY)
    if not keywords:
        print("未提取到关键词")
        return None

    # 获取用户输入的Query向量
    query_vector = get_embedding(user_input)
    # 归一化处理用户输入向量
    query_vector_norm = query_vector / np.linalg.norm(query_vector)

    fused_vectors = []
    for keyword in keywords:
        # 获取关键词向量
        keyword_vector = get_embedding(keyword)
        # 归一化处理关键词向量
        keyword_vector_norm = keyword_vector / np.linalg.norm(keyword_vector)
        # 计算组合向量v_i
        v_i = keyword_vector_norm + alpha * query_vector_norm
        fused_vectors.append(v_i)

    return np.array(fused_vectors)


# 示例用法
user_input = "施工单位未按合同规定品牌选择建筑材料。该项目B座施工单位江苏中粟建设工程有限公司在投标文件中承诺用材为“钢筋：青钢、莱钢、济钢”。实际所购钢筋品牌主要为日照钢铁、连云港亚新钢铁、连云港兴鑫钢铁、徐州东亚钢铁、江苏镔鑫钢铁、盐城联鑫钢铁、石横特钢等，总量达2134.26吨，均为投标文件及合同所规定以外品牌，建设单位、监理单位均未对钢筋品牌更换提出异议。" # 替换为实际用户输入
alpha = 0.5  # 调整关键词的超参权重

fused_vectors = fuse_keywords_and_query(user_input, alpha)
if fused_vectors is not None:
    print("融合后的向量形状:", fused_vectors.shape)