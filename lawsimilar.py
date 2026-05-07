import requests
import json
import numpy as np
import sys
import os

# 添加项目根目录到Python路径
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

def calculate_similarity(fused_vectors, regulation_embedding):
    # 计算融合向量与法规向量的相似度
    similarities = []
    for vector in fused_vectors:
        similarity = np.dot(vector, regulation_embedding) / (np.linalg.norm(vector) * np.linalg.norm(regulation_embedding))
        similarities.append(similarity)
    return max(similarities)

def retrieve_regulations_from_ragflow(user_input, api_key, alpha=0.5, top_k=5):
    # 融合关键词和用户输入得到向量
    fused_vectors = fuse_keywords_and_query(user_input, alpha)
    if fused_vectors is None:
        print("无法进行相似度计算")
        return None

    # 构造请求体
    request_body = {
        "question": user_input,
        "dataset_ids": ["eadfa47ab79011ef9c020242ac130006"],  # 替换为实际的数据集 ID 列表
        "document_ids": [],  # 替换为实际的文档 ID 列表
        "page": 1,
        "page_size": 10,
        "similarity_threshold": 0.5,
        "vector_similarity_weight": 0.5,
        "top_k": top_k,
        "rerank_id": None,
        "keyword": True,
        "highlight": True,
        "rerank": True
    }

    # 设置请求头
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 发送 POST 请求到 RAGflow API
    response = requests.post(
        "http://10.100.104.22/api/v1/retrieval",
        headers=headers,
        data=json.dumps(request_body)
    )

    # 检查响应状态码
    if response.status_code == 200:
        response_data = response.json()
        # 检查返回数据格式
        if "data" in response_data and isinstance(response_data["data"], list):
            regulations = response_data["data"]
            # 计算相似度并筛选前五个
            similar_regs = []
            for reg in regulations:
                if isinstance(reg, dict) and "embedding" in reg and isinstance(reg["embedding"], list):
                    reg_embedding = np.array(reg["embedding"])
                    similarity = calculate_similarity(fused_vectors, reg_embedding)
                    similar_regs.append({
                        "name": reg.get("name", "未知法律"),
                        "article_number": reg.get("article_number", "未知条款"),
                        "similarity": similarity
                    })
                else:
                    print(f"法规数据格式错误: {reg}")
            # 按相似度从高到低排序
            similar_regs.sort(key=lambda x: x["similarity"], reverse=True)
            # 返回最相似的 top_k 个法规
            return similar_regs[:top_k]
        else:
            print(f"返回的法规数据格式不符合预期: {response_data}")
            return None
    else:
        print(f"请求失败，状态码：{response.status_code}")
        print(response.text)
        return None

# 示例用法
user_input = ("施工单位未按合同规定品牌选择建筑材料。该项目B座施工单位江苏中粟建设工程有限公司在投标文件中承诺用材为“钢筋：青钢、莱钢、济钢”。"
              "实际所购钢筋品牌主要为日照钢铁、连云港亚新钢铁、连云港兴鑫钢铁、徐州东亚钢铁、江苏镔鑫钢铁、盐城联鑫钢铁、石横特钢等，总量达2134.26吨，"
              "均为投标文件及合同所规定以外品牌，建设单位、监理单位均未对钢筋品牌更换提出异议。")  # 替换为实际用户输入
api_key = "ragflow-FjNTU5NDVlMDdiMTExZjBiNGM1MDI0Mm"  # 替换为实际的 API 密钥

# 检索法规
similar_regulations = retrieve_regulations_from_ragflow(user_input, api_key)
if similar_regulations:
    print("最相似的法规：")
    for reg in similar_regulations:
        print(f"法律名称: {reg['name']}, 第{reg['article_number']}条, 相似度: {reg['similarity']:.4f}")
else:
    print("未能检索到法规")