import os
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
from huggingface_hub import snapshot_download
from trl import SFTTrainer, SFTConfig

# 设置环境变量避免 tokenizer 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ----- 可配置参数 -----
MODEL_ID = "Qwen/Qwen3.5-2B"
LOCAL_MODEL_DIR = "./qwen35_model"
OUTPUT_DIR = "./qwen35-lora-gpu"
DATA_PATH = "./chat_data.jsonl"          # 明文数据文件路径（可直接修改）

# 训练超参数
MAX_LENGTH = 512
BATCH_SIZE = 4
GRAD_ACCUM = 4
EPOCHS = 3
LR = 1e-4
WARMUP_RATIO = 0.03
MAX_GRAD_NORM = 1.0

# LoRA 参数
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def load_data_from_file(file_path: str):
    """从明文 JSONL 文件读取数据，返回列表（每行一个 dict）"""
    data_list = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                data_list.append(obj)
            except json.JSONDecodeError:
                print(f"警告: 跳过无效 JSON 行: {line[:100]}")
    return data_list


def main():
    # ----- 0. 直接加载明文数据 -----
    print("正在加载数据...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"数据文件不存在: {DATA_PATH}")
    data_list = load_data_from_file(DATA_PATH)
    print(f"加载成功，共 {len(data_list)} 条数据")

    # ----- 1. 检查 GPU -----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    if device == "cuda":
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB")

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
    # 显示一条样例确认结构
    if len(dataset) > 0:
        print("   样例数据:", dataset[0])

    # ----- 5. 加载模型（4-bit）-----
    print("4. 加载基座模型（4-bit 量化）...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_DIR,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    print("   模型加载完成")

    # ----- 6. 准备 k-bit 训练（梯度检查点）-----
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    print("   梯度检查点已启用")

    # ----- 7. 配置 LoRA -----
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

    # ----- 8. 配置 SFT 训练参数（使用 SFTConfig）-----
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
        bf16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        save_strategy="steps",
        report_to="none",
        dataloader_num_workers=4,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        # 关键参数：仅对回复部分计算损失
        completion_only_loss=True,
        assistant_only_loss=True,
        # 指定最大序列长度（分词时截断）
        max_length=MAX_LENGTH,
        # 使用 messages 格式，SFTTrainer 会自动识别
    )

    # ----- 9. 初始化 SFTTrainer -----
    print("7. 初始化 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,          # 原始数据集（包含 messages）
        processing_class=tokenizer,
    )

    # ----- 10. 开始训练 -----
    print("8. 开始训练...")
    trainer.train()

    # ----- 11. 保存 LoRA 模型 -----
    print("9. 保存 LoRA 模型...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"训练完成！模型已保存至 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()