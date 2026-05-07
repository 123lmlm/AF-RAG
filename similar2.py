import torch
from transformers import BertTokenizer, BertModel
from torch.nn import functional as F

class BertSimilarityCalculator:
    def __init__(self,model_name="D:\\PycharmProject\\bert-base-chinese", device='cuda' if torch.cuda.is_available() else 'cpu'):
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

# 使用示例
if __name__ == "__main__":
    # 初始化相似度计算器
    similarity_calculator = BertSimilarityCalculator()

    # 示例文本
    text1 = ("根据提示词，请分析以下问题违反了哪些法律问题："
             "施工单位未按合同规定品牌选择建筑材料。该项目B座施工单位江苏中粟建设工程有限公司在投标文件中承诺用材为“钢筋：青钢、莱钢、济钢”。"
             "实际所购钢筋品牌主要为日照钢铁、连云港亚新钢铁、连云港兴鑫钢铁、徐州东亚钢铁、江苏镔鑫钢铁、盐城联鑫钢铁、石横特钢等，总量达2134.26吨，均为投标文件及合同所规定以外品牌，"
             "建设单位、监理单位均未对钢筋品牌更换提出异议。")

    text2 ="抽象法律概念:未公示中标候选人 → 招投标程序违法（违反公开透明原则）,提前签发中标通知 → 行政程序违规（违反结果公示规定）"
    "具体违反的法律法规及条款内容,1.《中华人民共和国招标投标法》第四十五条第二款：'依法必须进行招标的项目，招标人应当自收到评标报告之日起3日内公示中标候选人，公示期不得少于3日。'"
    "第五十四条第一款：依法必须进行招标的项目，招标人应当自确定中标人之日起15日内，向有关行政监督部门提交招标投标情况的书面报告。"
    "2.《中华人民共和国政府采购法实施条例》第四十三条第一款：采购人或者采购代理机构应当自中标、成交供应商确定之日起2个工作日内，发出中标、成交通知书，并在省级以上人民政府财政部门指定的媒体上公告中标、成交结果。"
    "3.《工程建设项目施工招标投标办法》（七部委令第30号）第六十二条第一款：依法必须进行施工招标的工程，招标人应当自收到评标报告之日起3日内公示中标候选人，公示期不得少于3日。"

    # 计算相似度
    similarity = similarity_calculator.compute_similarity(text1, text2)
    print(f"文本相似度: {similarity:.4f}")