# 安装必要的库
# pip install bart_score

from bart_score import BARTScorer
import re

# 初始化 BARTScorer
# 使用预训练的 BART 模型，这里以 facebook/bart-large-cnn 为例
bart_scorer = BARTScorer(device='cuda:0' if torch.cuda.is_available() else 'cpu', checkpoint='facebook/bart-large-cnn')


# 示例：调用 DeepSeek 模型获取回答的函数（需要你根据实际情况实现）
def get_deepseek_response(prompt):
    # 这里只是一个示例，你需要替换为实际调用 DeepSeek 模型的代码
    return "这是 DeepSeek 模型的回答，可能包含关键性实体和违反的法律法规。"


# 提取关键性实体和违反的法律法规
def extract_key_entities_and_laws(text):
    # 使用正则表达式提取关键性实体和违反的法律法规
    # 这里只是一个简单的示例，你需要根据实际情况调整正则表达式
    key_entities = re.findall(r'\b关键性实体：(.*?)\b', text)
    laws = re.findall(r'\b违反的法律法规：(.*?)\b', text)
    return key_entities, laws


# 使用 BARTScore 计算相似度
def calculate_bartscore_similarity(text1, text2):
    # 使用 BARTScorer 计算相似度
    score = bart_scorer.score([text1], [text2])[0]
    return score


# 主函数
def optimize_prompt(prompt, threshold=0.7):
    # 获取 DeepSeek 模型的回答
    response = get_deepseek_response(prompt)

    # 提取关键性实体和违反的法律法规
    key_entities, laws = extract_key_entities_and_laws(response)

    # 提取问题中的关键性实体和违反的法律法规
    question_key_entities, question_laws = extract_key_entities_and_laws(prompt)

    # 构造用于相似度计算的文本
    response_text = " ".join(key_entities + laws)
    question_text = " ".join(question_key_entities + question_laws)

    # 计算相似度
    similarity = calculate_bartscore_similarity(question_text, response_text)

    # 如果相似度低于阈值，优化提示词
    if similarity < threshold:
        print(f"BARTScore 相似度为 {similarity:.2f}，低于阈值 {threshold}，需要优化提示词。")
        # 在这里添加优化提示词的逻辑
        # 例如：优化后的提示词 = optimize_prompt_logic(prompt)
        # return optimized_prompt
    else:
        print(f"BARTScore 相似度为 {similarity:.2f}，高于阈值 {threshold}，无需优化。")
        return prompt


# 示例使用
prompt = "这是一个示例问题，包含关键性实体：公司A，违反的法律法规：《中华人民共和国审计法》。"
optimized_prompt = optimize_prompt(prompt)
print("优化后的提示词：", optimized_prompt)