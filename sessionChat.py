import requests
import json

# 配置 API 密钥和基础 URL
#api_key = "ragflow-FjNTU5NDVlMDdiMTExZjBiNGM1MDI0Mm"
#base_url = "http://10.100.104.22:9380"
chat_id = "c66be2fe089711f0ae025aa541d73302"  # 替换为您的 chat_id

# 设置API的基础URL和API密钥
base_url = "http://10.100.104.22/api/v1"
api_key = "ragflow-FjNTU5NDVlMDdiMTExZjBiNGM1MDI0Mm"

# 设置请求头
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}


# 创建新会话
def create_new_conversation():
    url = f"{base_url}/new_conversation"
    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        conversation_data = response.json()
        conversation_id = conversation_data.get("data", {}).get("id")
        if conversation_id:
            print(f"New conversation ID: {conversation_id}")
            return conversation_id
        else:
            print("API响应不包含有效的会话ID。")
            return None
    else:
        print(f"请求失败，状态码: {response.status_code}")
        print(f"响应内容: {response.text}")
        return None

# 获取模型回答
def get_completion(conversation_id, message, model_name="deepseek-chat"):
    url_completion = f"{base_url}/completion"
    data = {
        "conversation_id": conversation_id,
        "messages": [
            {
                "role": "user",
                "content": message
            }
        ],
        "model": model_name
    }

    response = requests.post(url_completion, json=data, headers=headers)

    if response.status_code == 200:
        try:
            last_answer = ""
            for line in response.text.splitlines():
                if line.startswith("data:"):
                    line_content = line[len("data:"):]
                    try:
                        json_data = json.loads(line_content)
                        if "data" in json_data and isinstance(json_data["data"], dict):
                            last_answer = json_data["data"].get("answer", "")
                        elif json_data["data"] is True:
                            break
                    except json.JSONDecodeError as e:
                        print(f"无法解析JSON: {e}")
                        continue
            return last_answer
        except ValueError as e:
            print(f"JSON解析失败: {e}")
            return None
    else:
        print(f"请求失败，状态码: {response.status_code}")
        print(f"响应内容: {response.text}")
        return None

def main():
    # 创建新会话
    conversation_id = create_new_conversation()
    if not conversation_id:
        return

    # 获取模型回答
    user_question = "这是一个示例问题，包含关键性实体：公司A，违反的法律法规：《中华人民共和国审计法》。"
    model_answer = get_completion(conversation_id, user_question)
    if model_answer:
        print("模型的回答:", model_answer)
    else:
        print("无法获取模型的回答。")

if __name__ == "__main__":
    main()