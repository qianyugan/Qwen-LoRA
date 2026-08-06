# merge_and_save.py
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_DIR = "./qwen35_model"
LORA_ADAPTER_DIR = "./qwen35-lora-gpu"
MERGED_DIR = "./Dazhuang_LLM"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    trust_remote_code=True,
    torch_dtype="auto",   # 自动选择合适精度
    device_map="cpu",
)
model = PeftModel.from_pretrained(model, LORA_ADAPTER_DIR)
model = model.merge_and_unload()   # 合并 LoRA 权重

model.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print(f"合并后模型已保存至 {MERGED_DIR}")