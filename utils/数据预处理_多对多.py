import pandas as pd
import glob
import json
import re
from tqdm import tqdm

MY_NAME = "微信昵称"
DATA_DIR = "../data/wechat"
OUTPUT_FILE = "../chat_data.jsonl"

# 脱敏规则
PHONE_PATTERN = re.compile(r'\b1[3-9]\d{9}\b')
ID_PATTERN = re.compile(r'\b\d{15}\b|\b\d{17}[\dXx]\b')

# ---------- 自定义词汇替换规则 ----------
REPLACE_MAP = {
    "名字": "大壮"
}

REPLACE_PATTERNS = [
    # (re.compile(r'\[.*?\]'), ''),  # 可根据需要启用
]

def apply_custom_replacements(text: str) -> str:
    for old, new in REPLACE_MAP.items():
        text = text.replace(old, new)
    # for pattern, repl in REPLACE_PATTERNS:
    #     text = pattern.sub(repl, text)
    return text

def desensitize(text: str) -> str:
    text = PHONE_PATTERN.sub('[隐私]', text)
    text = ID_PATTERN.sub('[隐私]', text)
    return text

# 过滤敏感词（原代码中的检查列表）
SENSITIVE_KEYWORDS = ["撤回", "[", "]", "通话", "转账", "红包", "老师", "@", "拍", "打招呼", "支付", "你已添加了"]

def contains_sensitive(text: str) -> bool:
    """检查文本是否包含任何敏感关键词"""
    return any(kw in text for kw in SENSITIVE_KEYWORDS)

def process_one_file(filepath):
    df = pd.read_csv(filepath)
    df['CreateTime'] = pd.to_datetime(df['CreateTime'])
    df = df.sort_values('CreateTime')
    df = df[df['type_name'] == 'text']
    if df.empty:
        return []

    MAX_MSG_LEN = 128
    msgs = []
    for _, row in df.iterrows():
        msg = str(row['msg']).strip()
        if not msg:
            continue
        msg = desensitize(msg)
        msg = apply_custom_replacements(msg)
        if len(msg) > MAX_MSG_LEN:
            continue
        speaker = "我" if row['is_sender'] == 1 else "对方"
        msgs.append((speaker, msg))

    if len(msgs) < 2:
        return []

    # 合并连续相同发言者
    blocks = []
    cur_speaker = None
    cur_list = []
    for speaker, msg in msgs:
        if speaker != cur_speaker:
            if cur_speaker is not None:
                blocks.append((cur_speaker, cur_list))
            cur_speaker = speaker
            cur_list = [msg]
        else:
            cur_list.append(msg)
    if cur_speaker is not None:
        blocks.append((cur_speaker, cur_list))

    samples = []
    # 只处理“我”且前面有“对方”的块
    for i, (speaker, msg_list) in enumerate(blocks):
        if speaker != "我":
            continue
        if i == 0 or blocks[i - 1][0] != "对方":
            continue

        prev_msgs = blocks[i - 1][1]
        prev_tail = prev_msgs[-5:] if len(prev_msgs) > 5 else prev_msgs
        if not prev_tail:
            continue

        my_tail = msg_list[-5:] if len(msg_list) > 5 else msg_list
        if not my_tail:
            continue

        user_content = "\n".join(prev_tail)
        assistant_content = "\n".join(my_tail)

        # 过滤敏感词：检查两条内容的拼接
        combined = user_content + "\n" + assistant_content
        if contains_sensitive(combined):
            continue

        # 构造符合 Qwen 微调格式的样本
        sample = {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        samples.append(sample)

    return samples

def main():
    files = glob.glob(f"{DATA_DIR}/*.csv")
    print(f"找到 {len(files)} 个文件")

    all_samples = []
    seen = set()  # 用于去重，存储 JSON 字符串

    for f in tqdm(files, desc="处理文件"):
        samples = process_one_file(f)
        for sample in samples:
            # 将字典转为稳定的 JSON 字符串用于去重
            key = json.dumps(sample, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                all_samples.append(sample)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"共生成 {len(all_samples)} 条训练样本，保存至 {OUTPUT_FILE}")

if __name__ == "__main__":
    main()