#!/usr/bin/env python3
"""
数据加密脚本
用法: python encrypt_data.py <原始jsonl文件> <输出加密文件>
将生成一个随机密钥并打印，请妥善保存该密钥。
"""

import sys
from cryptography.fernet import Fernet

def main():
    if len(sys.argv) != 3:
        print("用法: python encrypt_data.py <输入.jsonl> <输出.enc>")
        sys.exit(1)

    infile, outfile = sys.argv[1], sys.argv[2]

    # 生成密钥（Fernet密钥是base64编码的32字节）
    key = Fernet.generate_key()
    print(f"【请保存此密钥】: {key.decode()}")

    f = Fernet(key)
    with open(infile, 'rb') as fin:
        plain_data = fin.read()
    encrypted_data = f.encrypt(plain_data)

    with open(outfile, 'wb') as fout:
        fout.write(encrypted_data)

    print(f"加密完成，密文已保存至: {outfile}")

if __name__ == "__main__":
    main()