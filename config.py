# ========== 文本处理配置 ==========
# 文本切块大小（字符数），建议值：400-500
CHUNK_SIZE = 450

# 文本块重叠大小（字符数），用于保持上下文连贯性
CHUNK_OVERLAP = 50

# 向量检索时返回的最相似文本块数量
TOP_K = 3


# ========== 向量数据库配置 ==========
# ChromaDB 持久化存储目录
PERSIST_DIR = "./chroma_db"

# 默认学生手册 PDF 文件路径
PDF_PATH = "./data/student_handbook.pdf"


# ========== Embedding 模型配置 ==========
# 用于生成文本向量的模型名称
# 使用 BAAI/bge-large-zh，这是任务书指定的模型
EMBEDDING_MODEL = "BAAI/bge-large-zh"


# ========== 防幻觉机制配置 ==========
# 相似度距离阈值，用于过滤不相关的检索结果
# 距离越小表示越相似，超过此阈值视为不相关
# 当所有检索结果的 distance > SIMILARITY_THRESHOLD 时，拒绝回答
SIMILARITY_THRESHOLD = 1.5


# ========== 大模型配置 ==========
# LLM 温度参数，控制输出的随机性
# 值越小输出越确定，值越大输出越多样
LLM_TEMPERATURE = 0.3

# LLM 最大输出 token 数
LLM_MAX_TOKENS = 2048


# ========== 模型基础 URL 映射 ==========
# 不同模型对应的 API 基础地址
BASE_URL_MAP = {
    "deepseek-chat": "https://api.deepseek.com/v1",
    "qwen-plus": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "gpt-3.5-turbo": "https://api.openai.com/v1"
}


# ========== 拒绝回答话术 ==========
# 当检索不到相关内容时的标准回复（老师指定话术，不得修改）
REJECT_RESPONSE = "《学生手册》中未查询到相关规定，请咨询辅导员"