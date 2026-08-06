import os
import sys
import argparse
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from huggingface_hub import snapshot_download
from cryptography.fernet import Fernet

# 引入 SFTTrainer 和 SFTConfig
from trl import SFTTrainer, SFTConfig

# 设置环境变量避免 tokenizer 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ----- 可配置参数 -----
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_MODEL_DIR = "./qwen25_05b_model"
OUTPUT_DIR = "./qwen25-05b-lora-cpu"

# 训练超参数（CPU 上建议适当调小 batch size 或梯度累积步数）
MAX_LENGTH = 512
BATCH_SIZE = 8  # 可根据内存调整
GRAD_ACCUM = 4
EPOCHS = 2
LR = 5e-5
WARMUP_RATIO = 0.03
MAX_GRAD_NORM = 1.0

# LoRA 参数
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3.5 LoRA 微调（CPU 版本）")
    parser.add_argument("--encrypted_data", type=str, required=True, help="加密的数据文件路径")
    parser.add_argument("--key", type=str, required=True, help="密钥")
    return parser.parse_args()


def decrypt_data_to_memory(encrypted_path: str, key: str):
    """解密数据并返回 Python 对象列表（每行一个 dict）"""
    fernet = Fernet(key.encode())
    with open(encrypted_path, 'rb') as f:
        ciphertext = f.read()
    plaintext = fernet.decrypt(ciphertext).decode('utf-8')
    data_list = []
    for line in plaintext.splitlines():
        if line.strip():
            try:
                obj = json.loads(line)
                data_list.append(obj)
            except json.JSONDecodeError:
                print(f"警告: 跳过无效 JSON 行: {line[:100]}")
    return data_list


def main():
    args = parse_args()

    # ----- 0. 解密数据到内存 -----
    print("正在解密数据...")
    try:
        data_list = decrypt_data_to_memory(args.encrypted_data, args.key)
        print(f"解密成功，共 {len(data_list)} 条数据")
    except Exception as e:
        print(f"解密失败: {e}")
        sys.exit(1)

    # ----- 1. 检查设备（强制 CPU）-----
    device = "cpu"
    print(f"使用设备: {device}")

    # ----- 2. 准备模型（下载到本地）-----
    print("1. 准备模型...")
    if not os.path.exists(LOCAL_MODEL_DIR) or not os.listdir(LOCAL_MODEL_DIR):
        print("   开始下载模型...")
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=LOCAL_MODEL_DIR,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print("   下载完成。")
    else:
        print("   本地已有模型，直接使用。")

    # ----- 3. 加载 Tokenizer -----
    print("2. 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        LOCAL_MODEL_DIR,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"   pad_token_id: {tokenizer.pad_token_id}")

    # ----- 4. 从内存构建数据集（原始格式，不进行分词）-----
    print("3. 从内存构建数据集...")
    dataset = Dataset.from_list(data_list)
    del data_list  # 释放内存
    print(f"   数据集加载完成，共 {len(dataset)} 条样本")
    if len(dataset) > 0:
        print("   样例数据:", dataset[0])

    # ----- 5. 加载模型（全精度，CPU）-----
    print("4. 加载基座模型（全精度，CPU）...")
    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_DIR,
        trust_remote_code=True,
        device_map="cpu",  # 强制 CPU
        torch_dtype=torch.float32,  # 使用 float32
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    print("   模型加载完成")

    # （CPU 上不需要梯度检查点，跳过 prepare_model_for_kbit_training 和 gradient_checkpointing_enable）

    # ----- 6. 配置 LoRA -----
    print("5. 配置 LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ----- 7. 配置 SFT 训练参数（使用 SFTConfig）-----
    print("6. 设置 SFT 训练参数...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=False,
        bf16=False,  # CPU 上禁用混合精度
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        save_strategy="steps",
        report_to="none",
        dataloader_num_workers=4,
        optim="adamw_torch",  # 使用标准 PyTorch AdamW
        gradient_checkpointing=False,  # CPU 上不建议开启
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        # 关键参数：仅对回复部分计算损失
        completion_only_loss=True,
        assistant_only_loss=True,
        # 指定最大序列长度（分词时截断）
        max_length=MAX_LENGTH,
        # 数据格式为 messages，SFTTrainer 会自动识别
    )

    # ----- 8. 初始化 SFTTrainer -----
    print("7. 初始化 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,  # 原始数据集（包含 messages）
        processing_class=tokenizer,
    )

    # ----- 9. 开始训练 -----
    print("8. 开始训练...")
    trainer.train()

    # ----- 10. 保存 LoRA 模型 -----
    print("9. 保存 LoRA 模型...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"训练完成！模型已保存至 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
