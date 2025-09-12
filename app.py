import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = "/home/shj/llm_project/model/Qwen2.5-0.5B"
ADAPTER_PATH = "/home/shj/llm_project/llm_lora/results/checkpoint-313"

print("正在加载基础模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    dtype = torch.bfloat16,
    device_map = "auto"
)

print("正在加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


print("正在应用LoRA适配器...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

model.eval()

print("模型和分词器加载完成，服务准备就绪！")

# --- 3. 初始化FastAPI应用 ---
app = FastAPI()

# --- 4. 定义请求和响应的数据模型 (使用Pydantic) ---
class Query(BaseModel):
    prompt: str
    context: str=""

class Response(BaseModel):
    text: str

# --- 5. 创建API端点 ---
@app.post("/generate", response_model=Response)
async def generate(query: Query):
    """
    接收prompt和context，生成模型响应。
    """
    # a. 构建和训练时完全一致的prompt
    # 这是保证模型表现的关键！
    if query.context:
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{query.prompt}

### Input:
{query.context}

### Response:
"""
    else:
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{query.prompt}

### Response:
"""
        
    # b. 使用分词器编码
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # c. 模型生成
    # max_new_tokens 控制生成文本的最大长度
    outputs = model.generate(**inputs, max_new_tokens=256, eos_token_id=tokenizer.eos_token_id)
    
    # d. 解码生成的结果，并跳过输入的prompt部分
    generated_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    
    return Response(text=generated_text)

# (可选) 添加一个根路径用于健康检查
@app.get("/")
def read_root():
    return {"status": "ok"}



