# 基于 Streamlit 与 RAG 架构的校园智能校务助手 MVP

## 🎯 项目简介

本项目是一个基于 **RAG（检索增强生成）** 架构的校园智能校务助手，能够根据《学生手册》精准回答学生的校务咨询问题。系统采用 Streamlit 作为前端框架，ChromaDB 作为向量数据库，支持多种大模型 API（DeepSeek、Qwen、OpenAI）。

---

## 🛠️ 技术栈

| 模块 | 技术 | 版本要求 |
|------|------|---------|
| 前端框架 | Streamlit | ≥ 1.30.0 |
| 向量数据库 | ChromaDB | ≥ 0.4.22 |
| Embedding 模型 | sentence-transformers | ≥ 2.3.0 |
| 大模型接口 | OpenAI API | ≥ 1.0.0 |
| PDF 解析 | PyPDF | ≥ 4.0.0 |
| 检索框架 | LangChain | ≥ 0.2.0 |

---

## 📋 环境要求

- **Python 版本**：3.10+
- **操作系统**：Windows / macOS / Linux

---

## 🚀 安装步骤

```bash
# 1. 克隆项目（或下载源码）
git clone <repository-url>
cd campus-rag-assistant

# 2. 创建虚拟环境（推荐）
python -m venv venv

# 3. 激活虚拟环境
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 4. 安装依赖
pip install -r requirements.txt
```

---

## 🎮 运行步骤

```bash
streamlit run app.py
```

运行后在浏览器中打开显示的本地地址（通常为 `http://localhost:8501`）。

---

## 💡 使用说明

### 基础使用

1. **准备文档**：将《学生手册》PDF 文件放入 `data/` 目录，命名为 `student_handbook.pdf`（默认文件名）
2. **配置 API**：在侧边栏输入您的 API Key，并选择对应的模型（DeepSeek、Qwen、OpenAI）
3. **开始提问**：在对话框中输入关于学生手册的问题，例如：
   - "请假流程是什么？"
   - "奖学金评定标准有哪些？"
   - "宿舍管理规定是什么？"

### 动态文档上传

系统支持上传自定义 PDF 文件：

1. 在侧边栏点击"上传自定义 PDF 文件"
2. 支持拖拽上传或点击选择文件
3. 上传后系统自动完成：解析 → 文本切块 → 重建向量数据库索引
4. 显示提示："文档加载完成，共处理 X 个文本块"
5. 后续对话将基于新上传的文档进行问答

### 依据溯源

每次回答后，系统会显示"📚 查看依据溯源"按钮，点击可查看：
- 检索到的原始文本片段
- 片段相似度评分
- 来源页码

---

## 📁 项目结构

```
campus-rag-assistant/
├── app.py              # Streamlit 主入口，含 UI 和对话逻辑
├── rag_engine.py       # RAG 核心引擎：PDF 解析、向量化、检索
├── config.py           # 全局配置文件（所有常量集中管理）
├── requirements.txt    # Python 依赖清单
├── README.md           # 项目说明文档
├── .gitignore          # Git 忽略配置
└── data/               # 文档目录
    └── student_handbook.pdf  # 默认学生手册（需自行添加）
```

### 文件职责说明

| 文件 | 职责 |
|------|------|
| `app.py` | Streamlit 前端界面，处理用户输入、调用 RAG 引擎、展示对话和溯源 |
| `rag_engine.py` | RAG 核心逻辑：PDF 加载、文本切块、向量构建、相似性检索、防幻觉过滤 |
| `config.py` | 集中管理所有配置项：文本块大小、重叠度、向量库路径、模型参数、拒绝话术等 |

---

## ✨ 进阶功能

### 1. 动态文档加载 ✅ 已实现

- 支持侧边栏上传自定义 PDF 文件
- 自动重建向量数据库索引
- 显示处理进度和文本块数量
- 后续对话自动基于新文档

### 2. 精准条款引用（Citation） ✅ 已实现

- 每个文本块保留完整元数据：来源文档名（source）、页码（page）
- System Prompt 要求模型在回答末尾生成标准引用格式：`【依据：《广应科学生手册》第X条】`
- Expander 溯源区域展示完整的来源和页码信息

### 3. 防幻觉机制 ✅ 已实现

- 设置相似度距离阈值（SIMILARITY_THRESHOLD）
- 检索结果超过阈值时自动过滤
- 无有效结果时直接拒绝回答，不调用 LLM API
- 拒绝话术："《学生手册》中未查询到相关规定，请咨询辅导员"

---

## ⚙️ 配置说明

所有配置项均在 `config.py` 中管理：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `CHUNK_SIZE` | 450 | 文本切块大小（字符） |
| `CHUNK_OVERLAP` | 50 | 文本块重叠大小（字符） |
| `TOP_K` | 3 | 检索返回的最相似文本块数量 |
| `SIMILARITY_THRESHOLD` | 1.5 | 防幻觉距离阈值 |
| `EMBEDDING_MODEL` | BAAI/bge-large-zh | Embedding 模型名称 |
| `LLM_TEMPERATURE` | 0.3 | 大模型温度参数 |
| `LLM_MAX_TOKENS` | 2048 | 大模型最大输出 token 数 |

---

## 📝 注意事项

1. **API Key 安全**：API Key 仅在客户端使用，不会上传到服务器
2. **文档隐私**：上传的文档仅保存在本地，不会上传到云端
3. **向量数据库**：首次运行会在本地创建 `chroma_db/` 目录存储向量索引
4. **网络要求**：需要联网访问大模型 API 和 HuggingFace 模型仓库

---

## 📄 许可证

本项目仅供学习和教学使用。