import requests
import json


# --- 1. 定义API的地址 ---
# 这个地址必须和你启动uvicorn服务时看到的地址一致
API_URL = "http://127.0.0.1:8000/generate"

# --- 2. 准备要发送的数据 (Payload) ---
# 这个Python字典的结构，必须和FastAPI中定义的Pydantic模型 `Query` 一致
payload = {
    "prompt": "我应该如何学习微调大型语言模型？",
    "context": "我是一个有Python基础的开发者。"
}

# --- 3. 发送POST请求 ---
print("正在向API发送请求...")
print(f"请求数据: {json.dumps(payload, indent=2, ensure_ascii=False)}") # 打印美化后的JSON

try:
    # requests.post() 函数用于发送POST请求
    # - 第一个参数是URL
    # - json=payload: 这是一个非常方便的参数，requests库会自动：
    #   1. 将Python字典 `payload` 序列化成JSON字符串。
    #   2. 设置HTTP头中的 'Content-Type' 为 'application/json'。
    response = requests.post(API_URL, json=payload, timeout=60) # 设置60秒超时

    # --- 4. 处理响应 ---
    # 检查HTTP状态码，200表示成功
    if response.status_code == 200:
        # .json() 方法会将响应的JSON字符串反序列化成Python字典
        result = response.json()
        print("\n✅ 请求成功！")
        print(f"模型返回的文本: {result['text']}")
    else:
        # 如果状态码不是200，说明可能出错了
        print(f"\n❌ 请求失败，状态码: {response.status_code}")
        print(f"错误信息: {response.text}")

except requests.exceptions.RequestException as e:
    # 处理网络连接错误等问题
    print(f"\n❌ 请求异常: {e}")