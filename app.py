import json
import torch
from threading import Thread
from flask import Flask, request, render_template, Response, stream_with_context
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

app = Flask(__name__)

# ---------- 模型路径（请根据实际位置修改） ----------
MODEL_DIR = "./dazhuang_llm"  # 合并后的完整模型路径
# MODEL_DIR = "./previous/dazhuang_llm"          # 合并后的完整模型路径
# MODEL_DIR = "./qwen35_model"  # 合并后的完整模型路径

# ---------- 全局加载模型（启动时加载） ----------
print("正在加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    dtype=torch.float32,  # CPU 推荐 float32
    device_map="cpu",
    low_cpu_mem_usage=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("模型加载完成！")


@app.route('/')
def index():
    """渲染主页面"""
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    """
    流式对话接口
    请求体: JSON { "messages": [...], "temperature": 0.7, "top_p": 0.8, "max_new_tokens": 512, "enable_thinking": false }
    响应: 每行一个 JSON 对象，包含 "content" 字段，最后发送 {"done": true}
    """
    data = request.get_json()
    messages = data.get('messages', [])
    temperature = data.get('temperature', 1.0)
    top_p = data.get('top_p', 1.0)
    max_new_tokens = data.get('max_new_tokens', 512)
    enable_thinking = data.get('enable_thinking', False)

    # 应用聊天模板（支持 enable_thinking）
    try:
        template_kwargs = {"enable_thinking": enable_thinking}
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs
        )
    except Exception:
        # 若模板不支持该参数，回退
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")

    # 流式输出器
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_kwargs = dict(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1,
        streamer=streamer,
    )

    def generate():
        # 后台线程执行生成
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        # 从流中读取并逐块返回
        for new_text in streamer:
            yield json.dumps({"content": new_text}, ensure_ascii=False) + "\n"
        # 结束标记
        yield json.dumps({"done": True}, ensure_ascii=False) + "\n"

    return Response(stream_with_context(generate()), mimetype='text/event-stream')


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
