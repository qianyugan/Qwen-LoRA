#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
import argparse
from threading import Thread

# ----- 可配置参数（与训练时一致）-----
# MODEL_DIR = "./dazhuang_llm"  # 合并后的完整模型路径
MODEL_DIR = "./previous/dazhuang_llm"          # 合并后的完整模型路径
MAX_NEW_TOKENS = 512
TEMPERATURE = 1
TOP_P = 1
ENABLE_THINKING = False  # 默认关闭思考模式


def load_model():
    """加载合并后的完整模型（CPU 全精度）"""
    print(f"正在从 {MODEL_DIR} 加载模型（CPU）...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        dtype=torch.float32,  # CPU 推荐 float16
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    print("模型加载完成")
    return model


def load_tokenizer():
    """加载 tokenizer，配置对话模板"""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def chat(model, tokenizer, enable_thinking=False):
    """交互式对话，支持流式输出和思考模式控制"""
    print("\n" + "=" * 60)
    print(f"大壮-2B模型（CPU模式）对话已启动")
    print(f"思考模式: {'开启' if enable_thinking else '关闭'}")
    print("输入 'exit' 或 'quit' 退出")
    print("=" * 60 + "\n")

    messages = []  # 保存多轮对话历史

    while True:
        user_input = input("我: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("再见！")
            break

        # 添加用户消息
        messages.append({"role": "user", "content": user_input})

        # 应用聊天模板（Qwen3.5 内置模板支持 enable_thinking）
        try:
            template_kwargs = {}
            if enable_thinking:
                template_kwargs["enable_thinking"] = True
            else:
                template_kwargs["enable_thinking"] = False
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs  # enable_thinking=enable_thinking,   # 控制是否启用思考
            )
        except Exception as e:
            # 如果模板不支持该参数，回退到普通模式
            print(f"模板不支持 enable_thinking 参数，回退到普通模式")
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        # 编码输入
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")

        # 创建流式输出器
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,  # 只输出生成部分，不重复提示
            skip_special_tokens=True,  # 跳过 <|im_start|> 等特殊 token，但会在输出中保留正常内容
        )

        # 生成参数
        generation_kwargs = dict(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            streamer=streamer,
        )

        # 启动生成线程（因为 streamer 是阻塞的，必须放在线程中）
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        # 逐字打印回复
        print("大壮: ", end="", flush=True)
        full_response = ""
        for new_text in streamer:
            print(new_text, end="", flush=True)
            full_response += new_text
        print()  # 换行

        # 将完整回复加入历史（确保多轮对话上下文连贯）
        messages.append({"role": "assistant", "content": full_response.strip()})


def main():
    # 声明全局变量，以便在函数内修改它们的值（如果用户通过命令行参数修改）
    global MAX_NEW_TOKENS, TEMPERATURE, TOP_P

    parser = argparse.ArgumentParser(description="大壮-2B模型 CPU 对话应用（支持思考模式）")
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS, help="生成最大 token 数")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="采样温度")
    parser.add_argument("--top_p", type=float, default=TOP_P, help="核采样概率")
    parser.add_argument("--enable_thinking", action="store_true", help="启用思考模式（模型会输出推理过程）")
    args = parser.parse_args()

    # 更新全局参数（根据命令行输入）
    MAX_NEW_TOKENS = args.max_new_tokens
    TEMPERATURE = args.temperature
    TOP_P = args.top_p

    # 加载模型和 tokenizer
    model = load_model()
    tokenizer = load_tokenizer()

    # 启动对话
    chat(model, tokenizer, enable_thinking=args.enable_thinking)


if __name__ == "__main__":
    main()
