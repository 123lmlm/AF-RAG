import torch
from transformers import BertTokenizer, BertModel
from torch.optim import Adam
import numpy as np
import pickle
import os



class TextSimilarityOptimizer:
    def __init__(self, model_name="D:\\PycharmProject\\bert-base-uncased", device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.to(device)
        self.device = device

        # 冻结BERT模型的参数
        for param in self.model.parameters():
            param.requires_grad = False

        # 用于优化提示词的嵌入向量
        self.prompt_embedding = None
        self.optimizer = None

        # 存储历史相似度
        self.similarity_history = []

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

        # 计算余弦相似度
        similarity = torch.nn.functional.cosine_similarity(embedding1, embedding2)
        return similarity.item()

    def initialize_prompt(self, initial_prompt):
        """初始化提示词的嵌入向量"""
        inputs = self.tokenizer(initial_prompt, return_tensors='pt', padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        # 使用所有标记的平均嵌入作为提示词的初始表示
        self.prompt_embedding = outputs.last_hidden_state.mean(dim=1).requires_grad_(True)
        self.optimizer = Adam([self.prompt_embedding], lr=1e-3)

    def optimize_prompt(self, target_text, num_iterations=100):
        """优化提示词以提高与目标文本的相似度"""
        # 分词和编码目标文本
        inputs = self.tokenizer(target_text, return_tensors='pt', padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            target_outputs = self.model(**inputs)

        # 使用所有标记的平均嵌入作为目标文本的表示
        target_embedding = target_outputs.last_hidden_state.mean(dim=1)

        # 优化循环
        for _ in range(num_iterations):
            # 计算当前提示词嵌入与目标嵌入的相似度
            similarity = torch.nn.functional.cosine_similarity(self.prompt_embedding, target_embedding)
            loss = -similarity  # 我们要最大化相似度，所以取负值作为损失

            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # 记录最终相似度
        final_similarity = torch.nn.functional.cosine_similarity(self.prompt_embedding, target_embedding).item()
        self.similarity_history.append(final_similarity)
        return final_similarity

    def decode_prompt(self, max_length=50):
        """将优化后的嵌入向量解码为文本"""
        from transformers import T5Tokenizer, T5ForConditionalGeneration

        # 指定本地模型目录
        model_name = "D:\\PycharmProject\\t5-small"

        # 加载本地的T5模型和分词器
        tokenizer = T5Tokenizer.from_pretrained(model_name)
        model = T5ForConditionalGeneration.from_pretrained(model_name)

        # 将模型移动到GPU（如果可用）
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)

        # 将嵌入向量转换为文本
        with torch.no_grad():
            # 将嵌入向量通过模型的输出层
            input_ids = torch.argmax(self.prompt_embedding, dim=-1)

            # 解码为文本
            prompt_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)

        # 使用T5模型生成文本
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        outputs = model.generate(**inputs, max_length=max_length)
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        return generated_text

    def save_prompt_as_txt(self, file_path):
        """将优化后的提示词保存为txt文件"""
        prompt_text = self.decode_prompt()
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(prompt_text)

    def load_prompt_from_txt(self, file_path):
        """从txt文件加载提示词"""
        with open(file_path, 'r', encoding='utf-8') as f:
            prompt_text = f.read()
        self.initialize_prompt(prompt_text)


# 使用示例
if __name__ == "__main__":
    # 初始化优化器
    optimizer = TextSimilarityOptimizer()

    # 用户输入的文本
    text1 = "超预算支出260.96万元。局机关超预算支出172.05万元。市农机局部门预算批复561.74万元，其中：2012年266.48万元，2013年295.26万元。" \
        "行政经费支出738.79万元，其中：2012年345.09万元，2013年393.70万元。经计算，超预算支出172.05万元，其中：2012年73.61万元，2013年98.44万元。" \
        "市农机推广站超预算支出88.91万元。2012年超预算支出57.78万元、2013年超预算支出31.13万元。超预算支出的资金来源，主要是占用技术推广与培训等专项资金。"\

    text2 = "抽象法律概念：超预算支出260.96万元——>预算执行违规，占用技术推广专项资金——>专项资金挪用，连续两年超额支出行政经费——>行政开支失控" \
        "违反的核心法律法规《预算法》第35条▸违规事实：实际支出738.79万元超出批复预算561.74万元▸法条规定：各级政府、各部门、各单位的支出必须以经批准的预算为依据，未列入预算的不得支出" \
        "《预算法实施条例》第38条▸违规事实：挪用技术推广与培训资金88.91万元弥补超支▸法条规定：专项转移支付应当专款专用，任何单位和个人不得截留、挤占、挪用" \
        "《财政违法行为处罚处分条例》第6条▸违规事实：172万元行政经费超额占用项目资金▸罚则：责令改正，调整有关会计账目，追回有关财政资金" \
        "《党政机关厉行节约反对浪费条例》第12条▸违规事实：2013年行政经费393万较上年增长14%远超合理幅度▸规定：严格控制国内差旅费、公务接待费等一般性支出"

    # 初始提示词
    initial_prompt =  "【你是一名擅长从文本中提取关键词的审计助手。 首先请用一句精炼的语句总结给出的审计问题的行为，总结性语句中无需包含具体时间、实体以及数据，然后给出其可能涉及的工作领域。" \
        " 然后将总结性语句按照推理链进行抽取关键词： 1、总结出关键性实体：比如政府、公司、凭证不合规，预算超支、虚假信息 2、抽象法律概念：合同条款不符 → 合同欺诈 凭证不合规 → 会计凭证合规性 预算超支 → 预算支出管理 虚假信息 → 会计信息真实性 " \
        "示例参考： 原始问题：部分原始凭证不合规19.71万元。审计抽查发现，市旅游局未能提供2013年部分会议费的会议材料，计9.74万元。审计抽查发现，市旅游局2013年购买办公用品、汽车用品、酒等共计9.97万元，记账凭证后所附发票无规格型号、数量、单价，也未附明细清单。" \

    # 初始化提示词
    optimizer.initialize_prompt(initial_prompt)

    # 迭代优化提示词
    num_iterations = 3
    for i in range(num_iterations):
        print(f"\n迭代 {i + 1}/{num_iterations}")

        # 优化提示词
        similarity = optimizer.optimize_prompt(text1)
        print(f"优化后的相似度: {similarity:.4f}")

        # 解码提示词
        optimized_prompt = optimizer.decode_prompt()
        print(f"优化后的提示词: {optimized_prompt}")

        # 保存当前提示词为txt文件
        optimizer.save_prompt_as_txt(f"optimized_prompt_iter_{i}.txt")

    # 打印相似度历史
    print("\n相似度历史:")
    print(optimizer.similarity_history)