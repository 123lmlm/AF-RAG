import requests
import json
import torch
from transformers import BertTokenizer, BertModel
from torch.nn import functional as F

class BertSimilarityCalculator:
    def __init__(self, model_name="D:\\PycharmProject\\bert-base-chinese", device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.to(device)
        self.device = device

    def compute_similarity(self, text1, text2):
        """计算两段文本的语义相似度"""
        # 分词和编码
        inputs1 = self.tokenizer(text1, return_tensors='pt', padding=True, truncation=True).to(self.device)
        inputs2 = self.tokenizer(text2, return_tensors='pt', padding=True, truncation=True).to(self.device)

        # 获取嵌入向量
        with torch.no_grad():
            outputs1 = self.model(**inputs1)
            outputs2 = self.model(**inputs2)

        # 使用[CLS]标记的嵌入作为文本表示
        embedding1 = outputs1.last_hidden_state[:, 0, :].squeeze()
        embedding2 = outputs2.last_hidden_state[:, 0, :].squeeze()

        # 确保嵌入向量是一维的
        if len(embedding1.shape) > 1:
            embedding1 = embedding1.squeeze(0)
        if len(embedding2.shape) > 1:
            embedding2 = embedding2.squeeze(0)

        # 计算余弦相似度
        similarity = F.cosine_similarity(embedding1.unsqueeze(0), embedding2.unsqueeze(0))
        return similarity.item()

class DeepSeekPromptOptimizer:
    def __init__(self, api_key, model_name="deepseek-reasoner"):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = "https://api.deepseek.com/v1/chat/completions"

    def optimize_prompt(self, prompt, similarity, direction="higher"):
        """根据相似度调用DeepSeek API优化提示词"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # 根据相似度调整提示词的优化方向
        if direction == "higher":
            system_message = "你是一个提示词优化专家，请根据相似度分数优化以下提示词，使其更符合目标文本的语义。"
            user_message = (f"当前相似度为 {similarity:.4f}，请从以下几方面来优化提示词：1、细化关键性实体的提取：将关键性实体分解为更具体的要素"
                            f"2、增强抽象法律概念的法律关联性:更明确地指向具体的法律条款或领域"
                            f"3、提示词的结构要清晰"
                            f"请优化以下提示词以提高相似度：'{prompt}'")
        elif direction == "lower":
            system_message = "你是一个提示词优化专家，请根据相似度分数优化以下提示词，使其与目标文本的语义差异更大。"
            user_message = f"当前相似度为 {similarity:.4f}，请优化以下提示词以降低相似度：'{prompt}'"
        else:
            raise ValueError("Invalid direction. Use 'higher' or 'lower'.")

        data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.7,
            "max_tokens": 500
        }

        response = requests.post(self.base_url, headers=headers, data=json.dumps(data))
        if response.status_code == 200:
            optimized_prompt = response.json()["choices"][0]["message"]["content"]
            return optimized_prompt
        else:
            raise Exception(f"API request failed with status code {response.status_code}: {response.text}")

# 使用示例
if __name__ == "__main__":
    # 初始化相似度计算器
    similarity_calculator = BertSimilarityCalculator()

    # 示例文本
    text1 = ( "根据提示词帮我分析，以下审计问题违反了那些法律法规，并将法律法规中的第几条的内容列出来。未按规定取得建设用地规划许可证，该项目于2012年8月开工建设，2012年12月方取得建设用地规划许可证。"
              "抽象法律概念：未取得许可证 → 违反规划许可前置程序、行政审批合法性要求。先建后批 → 破坏建设管理秩序、规避行政监管。")

    text2 = ("法律问题分析 & 法规条款依据：(1) 违反《中华人民共和国城乡规划法》第三十八条:在城市、镇规划区内以出让方式提供国有土地使用权的，在国有土地使用权出让前，城市、县人民政府城乡规划主管部门应当依据控制性详细规划，提出出让地块的位置、使用性质、开发强度等规划条件，作为国有土地使用权出让合同的组成部分。未确定规划条件的地块，不得出让国有土地使用权。关联问题: 未取得许可证即开工，违反“先审批后建设”的法定程序。"
             "第四十条:在城市、镇规划区内进行建筑物、构筑物、道路、管线和其他工程建设的，建设单位或者个人应当向城市、县人民政府城乡规划主管部门或者省、自治区、直辖市人民政府确定的镇人民政府申请办理建设工程规划许可证。关联问题: 无证施工直接违反该条款的强制性规定。"
             "第六十四条:未取得建设工程规划许可证或者未按照建设工程规划许可证的规定进行建设的……由县级以上地方人民政府城乡规划主管部门责令停止建设；尚可采取改正措施消除对规划实施的影响的，限期改正……"
             "(2) 违反《中华人民共和国建筑法》第七条:建筑工程开工前，建设单位应当按照国家有关规定向工程所在地县级以上人民政府建设行政主管部门申请领取施工许可证。")


    # 计算相似度
    similarity = similarity_calculator.compute_similarity(text1, text2)
    print(f"文本相似度: {similarity:.4f}")

    # 初始化DeepSeek提示词优化器
    deepseek_optimizer = DeepSeekPromptOptimizer(api_key="sk-cca11c81f8cf44618997ef2e9f9ec2b1")

    # 初始提示词
    initial_prompt = "【你是一名擅长从文本中提取关键词的审计助手。 首先请用一句精炼的语句总结给出的审计问题的行为，总结性语句中无需包含具体时间、实体以及数据，然后给出其可能涉及的工作领域。" \
        " 然后将总结性语句按照推理链进行抽取关键词： 1、总结出关键性实体：比如政府、公司、凭证不合规，预算超支、虚假信息 2、抽象法律概念：合同条款不符 → 合同欺诈 凭证不合规 → 会计凭证合规性 预算超支 → 预算支出管理 虚假信息 → 会计信息真实性 " \
        "示例参考： 原始问题：部分原始凭证不合规19.71万元。审计抽查发现，市旅游局未能提供2013年部分会议费的会议材料，计9.74万元。审计抽查发现，市旅游局2013年购买办公用品、汽车用品、酒等共计9.97万元，记账凭证后所附发票无规格型号、数量、单价，也未附明细清单。" \
        " 总结性语句：市旅游局在会议费和办公用品采购中存在原始凭证不合规问题，凭证后所附发票无规格型号、数量、单价，也未附明细清单。 关键性实体：原始凭证不合规、发票规格不合法 抽象法律概念：原始凭证不合规 → 会计凭证完整性，发票规格不合法 → 凭证更正规范、原始凭证审核义务，未附明细清单 → 财务记录详细性 】"

    # 根据相似度优化提示词
    optimized_prompt = deepseek_optimizer.optimize_prompt(initial_prompt, similarity, direction="higher")
    print(f"优化后的提示词: {optimized_prompt}")