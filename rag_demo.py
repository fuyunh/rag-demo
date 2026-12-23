# -*- coding: utf-8 -*-
"""
最小 RAG 问答 Demo（中文）
流程：读取 docs/ 下的 Markdown/文本 -> 分块 -> TF-IDF 向量化 -> 余弦相似度检索 Top-K
      -> 拼装上下文 -> 调用 DeepSeek（可选）生成回答

不配置 API Key 也能运行：会打印检索到的上下文和最终发给模型的 Prompt。
用法：
    python rag_demo.py "SMANet 用了哪些技术？"
    python rag_demo.py --eval
    python rag_demo.py            # 交互模式，输入 quit 退出
"""

import os
import sys
import glob
import json
import requests
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
CHUNK_SIZE = 240          # 每个文本块的目标字符数
TOP_K = 3
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"


def load_documents(doc_dir=DOC_DIR):
    """读取 docs 目录下所有 .md/.txt，按段落聚合成文本块。"""
    chunks = []
    for path in sorted(glob.glob(os.path.join(doc_dir, "**", "*.md"), recursive=True) +
                       glob.glob(os.path.join(doc_dir, "**", "*.txt"), recursive=True)):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        # 按空行切段，再把短段落合并到 CHUNK_SIZE 左右
        buffer = ""
        for para in text.split("\n"):
            para = para.strip()
            if not para:
                if len(buffer) >= CHUNK_SIZE:
                    chunks.append({"source": os.path.basename(path), "text": buffer.strip()})
                    buffer = ""
                continue
            if len(buffer) + len(para) > CHUNK_SIZE and buffer:
                chunks.append({"source": os.path.basename(path), "text": buffer.strip()})
                buffer = para
            else:
                buffer = (buffer + "\n" + para).strip()
        if buffer.strip():
            chunks.append({"source": os.path.basename(path), "text": buffer.strip()})
    return chunks


def build_index(chunks):
    """用字符级 n-gram TF-IDF 做中文检索基线（不需要分词库）。"""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix


def retrieve(query, chunks, vectorizer, matrix, top_k=TOP_K):
    """返回相似度最高的 top_k 个文本块。"""
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix)[0]
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in order:
        results.append({
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"],
            "score": float(scores[idx]),
        })
    return results


def build_prompt(query, retrieved):
    """把检索结果拼进系统提示词，要求模型只依据给定材料回答。"""
    context = "\n\n".join(
        f"[来源：{r['source']}｜相关度 {r['score']:.2f}]\n{r['text']}"
        for r in retrieved
    )
    system = (
        "你是一个基于本地资料回答问题的助手。只能依据下面提供的参考材料作答，"
        "材料里没有的信息要明确说“资料中没有提到”，不要编造。回答用中文，简洁有条理。"
    )
    user = f"参考材料：\n{context}\n\n问题：{query}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def call_deepseek(messages, api_key):
    """调用 DeepSeek OpenAI 兼容接口；失败时返回错误信息。"""
    resp = requests.post(
        DEEPSEEK_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": DEEPSEEK_MODEL, "messages": messages, "temperature": 0.3},
        timeout=60,
    )
    if resp.status_code != 200:
        return f"[API 调用失败 {resp.status_code}] {resp.text[:300]}"
    return resp.json()["choices"][0]["message"]["content"]


def answer(query, chunks, vectorizer, matrix, api_key=None):
    retrieved = retrieve(query, chunks, vectorizer, matrix)
    messages = build_prompt(query, retrieved)

    print("=" * 70)
    print(f"问题：{query}")
    print("-" * 70)
    print("检索到的参考片段：")
    for i, r in enumerate(retrieved, 1):
        print(f"\n[{i}] {r['source']}（相关度 {r['score']:.3f}）")
        print(r["text"][:220] + ("..." if len(r["text"]) > 220 else ""))

    if api_key:
        print("-" * 70)
        print("模型回答：")
        print(call_deepseek(messages, api_key))
    else:
        print("-" * 70)
        print("未检测到 DEEPSEEK_API_KEY，以下是实际发给模型的 Prompt：")
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        print("\n设置密钥后可直接生成回答：")
        print("  export DEEPSEEK_API_KEY=你的key   # macOS/Linux")
        print("  set DEEPSEEK_API_KEY=你的key     # Windows CMD")
    print("=" * 70)


def run_eval(chunks, vectorizer, matrix):
    """用几个自带答案的问题做检索自测，观察 Top-K 是否命中正确文档。"""
    cases = [
        ("SMANet 项目用了哪些技术和指标？", "01_SMANet项目说明.md"),
        ("寒假实习沟通时要确认哪几件事？", "02_求职沟通要点.md"),
        ("实习证明和出勤时间怎么问？", "02_求职沟通要点.md"),
    ]
    print("检索自测（看 Top-K 是否包含目标文档）：")
    for query, expected in cases:
        results = retrieve(query, chunks, vectorizer, matrix, top_k=3)
        hit = any(r["source"] == expected for r in results)
        top1 = results[0]["source"] if results else "-"
        print(f"  {'✓' if hit else '✗'} {query}")
        print(f"    目标：{expected}｜Top1：{top1}｜Top3：{[r['source'] for r in results]}")


def main():
    chunks = load_documents()
    if not chunks:
        print(f"docs 目录下没有找到 .md/.txt 文件：{DOC_DIR}")
        sys.exit(1)
    vectorizer, matrix = build_index(chunks)
    api_key = os.environ.get("DEEPSEEK_API_KEY")

    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        run_eval(chunks, vectorizer, matrix)
        return

    if len(sys.argv) > 1:
        answer(" ".join(sys.argv[1:]), chunks, vectorizer, matrix, api_key)
        return

    print("RAG 问答 Demo（输入 quit 退出）")
    while True:
        try:
            query = input("\n请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break
        answer(query, chunks, vectorizer, matrix, api_key)


if __name__ == "__main__":
    main()
