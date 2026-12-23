# 最小 RAG 问答 Demo（中文）

一个零额外模型依赖、可直接跑通的检索增强生成（RAG）入门项目。把自己的项目资料、求职笔记放进 `docs/`，程序会检索相关片段、拼装 Prompt，再交给大模型回答。

## 一、RAG 是怎么跑的

```text
本地文档（Markdown / TXT）
   ↓ 分块（按段落，约 240 字一块）
文本块
   ↓ TF-IDF 字符 n-gram 向量化
向量矩阵
   ↓ 余弦相似度检索 Top-K
相关片段
   ↓ 拼进 Prompt（要求只依据材料回答）
大模型生成回答（可选，需 API Key）
```

- **分块**：文档太长不能一次性塞进模型，切成小块才能精准检索。
- **向量化**：把文字变成数字向量，语义相近的文本向量距离更近。这里用 TF-IDF 字符 n-gram 做基线，不需要下载中文分词模型。
- **检索**：用余弦相似度找最相关的 Top-K 个文本块。
- **拼装与生成**：把检索结果作为参考材料放进 Prompt，并约束模型“材料里没有就说没有”，减少编造（幻觉）。

## 二、运行方法

```bash
pip install -r requirements.txt

# 单次提问（不配置 Key 也能跑，会打印检索片段和完整 Prompt）
python rag_demo.py "SMANet 用了哪些技术？"

# 检索自测：检查几个问题能不能命中正确文档
python rag_demo.py --eval

# 交互模式
python rag_demo.py
```

接入 DeepSeek（OpenAI 兼容接口）后可直接生成回答：

```bash
# macOS / Linux
export DEEPSEEK_API_KEY="你的key"

# Windows CMD
set DEEPSEEK_API_KEY=你的key

python rag_demo.py "寒假实习要确认哪些事？"
```

## 三、换成自己的资料

把 Markdown 或 TXT 文件放进 `docs/` 目录即可，支持子目录。建议一份资料一个文件，文件名能看出主题（如 `01_SMANet项目说明.md`）。

## 四、面试可以怎么讲

**30 秒版本：**
> 我做过一个最小 RAG 问答系统，把项目文档分块后用 TF-IDF 字符 n-gram 向量化，通过余弦相似度检索 Top-K 片段，拼进 Prompt 并约束模型只依据本地材料回答，对接了 DeepSeek 接口；另外写了检索自测问题，验证目标文档能不能被召回。

**可能被追问的问题与回答方向：**

1. **为什么用 TF-IDF，不用 embedding？**
   TF-IDF 是零依赖的检索基线，适合先把链路跑通；它只看词面重合，对同义改写和语义泛化弱。生产环境会换成中文 embedding 模型（如 bge-small-zh）加向量数据库（FAISS、Chroma、Milvus）。

2. **怎么评估检索效果？**
   先构造一批“问题—标准答案所在文档”的测试集，看 Top-K 命中率（召回率）；再看回答是否引用了正确片段、有没有编造。可以进一步统计 MRR 等排序指标。

3. **怎么减少幻觉？**
   约束模型只依据检索材料回答、材料不足时明确说不知道；控制检索块长度和数量、对结果做去重和重排；回答后核对引用来源。

4. **怎么升级成完整 RAG 应用？**
   引入 embedding 模型和向量库；用 LangChain 或 LlamaIndex 编排加载、分块、检索、生成；加文档更新、权限、对话历史和评测集；后端用 FastAPI 封装接口，前端做简单问答页面。

5. **和 Agent 有什么区别？**
   RAG 解决“模型不知道私有资料”的问题，核心是检索；Agent 在此基础上增加任务拆解、工具调用、记忆和多轮规划。我在 WorldQuant 因子挖掘中用过 Claude Code CLI、ChatGPT Codex、WorkBuddy 等 Agent，做任务拆解、代码草稿生成和结果校验。

## 五、写进简历的一句话

> 独立实现最小 RAG 问答 Demo：完成文档分块、TF-IDF 向量化、Top-K 相似度检索与 Prompt 拼装，对接 DeepSeek API，并设计检索召回自测；了解 embedding、向量库与 LangChain 编排的升级路径。

注意：简历只写自己真正跑通过的内容；如果后续换成 embedding + 向量库，再更新描述。
