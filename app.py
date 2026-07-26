"""
Streamlit 前端应用：校园智能校务助手
严格遵循任务书规范，所有配置项来自 config.py
"""

import streamlit as st
import os
import shutil

# 从 rag_engine.py 导入 RAGPipeline 和 format_context（替换原来的 rag_core）
from rag_engine import RAGPipeline, format_context

# 从 config.py 导入所有配置项，避免硬编码
from config import (
    PDF_PATH,
    TOP_K,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    BASE_URL_MAP,
    REJECT_RESPONSE,
    PERSIST_DIR
)


# ========== 页面配置 ==========
st.set_page_config(
    page_title="校园智能校务助手",
    page_icon="🎓",
    layout="wide"
)


# ========== 侧边栏：安全配置区 ==========
with st.sidebar:
    st.header("⚙️ 安全配置")
    
    # API Key 输入（密码框，不显示明文）
    api_key = st.text_input(
        "请输入 API Key",
        type="password",
        placeholder="sk-xxxxxxxx",
        help="支持 DeepSeek、Qwen、OpenAI 等兼容格式"
    )
    
    # 模型选择
    model_option = st.selectbox(
        "选择模型",
        list(BASE_URL_MAP.keys()),  # 从配置中获取模型列表，避免硬编码
        help="需确保 API Key 对应所选模型服务商"
    )
    
    # 动态文档上传（进阶功能）
    st.divider()
    st.header("📄 动态文档")
    
    # 文件上传器，支持拖拽上传
    uploaded_file = st.file_uploader(
        "上传自定义 PDF 文件",
        type=["pdf"],
        accept_multiple_files=False,
        help="支持拖拽上传，上传后自动解析并重建知识库"
    )
    
    # 处理上传文件的逻辑
    if uploaded_file is not None:
        # 创建临时目录保存上传的文件
        os.makedirs("./data", exist_ok=True)
        
        # 保存上传的文件
        custom_path = "./data/uploaded_handbook.pdf"
        with open(custom_path, "wb") as f:
            f.write(uploaded_file.getvalue())
        
        # 显示上传成功提示
        st.success(f"✅ 文件上传成功：{uploaded_file.name}")
        
        # 清除旧的向量数据库和 RAG 管道实例
        if "rag_pipeline" in st.session_state:
            del st.session_state["rag_pipeline"]
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        
        # 重新初始化 RAG 管道（带进度提示）
        with st.spinner("🔄 正在解析文档、切块并重建索引..."):
            pipeline = RAGPipeline()
            success, chunk_count = pipeline.initialize_from_pdf(custom_path)
            
            if success and chunk_count > 0:
                # 保存新的 RAG 管道实例
                st.session_state.rag_pipeline = pipeline
                
                # 显示处理完成提示（关键：告知用户处理了多少个文本块）
                st.success(f"📚 文档加载完成，共处理 {chunk_count} 个文本块")
                
                # 提示用户可以开始提问
                st.info("💡 现在可以开始基于新文档进行问答")
            elif success and chunk_count == 0:
                # 加载了已存在的向量数据库
                st.session_state.rag_pipeline = pipeline
                st.info("📚 已加载现有知识库")
            else:
                st.error("❌ 文档加载失败，请检查文件格式")
    
    # 初始化/重置按钮
    if st.button("🔄 重新构建知识库"):
        # 清除 session_state 中的 RAG 管道实例
        if "rag_pipeline" in st.session_state:
            del st.session_state["rag_pipeline"]
        
        # 清除向量数据库目录
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        
        st.success("知识库已清除，下次提问时将自动重建")


# ========== 初始化 RAG 管道 ==========
@st.cache_resource
def get_rag_pipeline(pdf_path: str = PDF_PATH):
    """
    初始化 RAG 管道（带缓存）
    
    @st.cache_resource：Streamlit 的缓存装饰器
    保证 RAG 管道只初始化一次，不随页面刷新重建
    
    Args:
        pdf_path: PDF 文件路径，默认使用 config.py 中的配置
        
    Returns:
        RAGPipeline: 初始化完成的 RAG 管道实例
    """
    pipeline = RAGPipeline()
    
    # 如果上传了自定义 PDF，优先使用
    if uploaded_file is not None:
        custom_path = "./data/uploaded_handbook.pdf"
        os.makedirs("./data", exist_ok=True)
        with open(custom_path, "wb") as f:
            f.write(uploaded_file.getvalue())
        success, _ = pipeline.initialize_from_pdf(custom_path)
    else:
        success, _ = pipeline.initialize_from_pdf(pdf_path)
    
    # 如果初始化失败，显示错误信息并停止
    if not success:
        st.error("❌ 未找到学生手册 PDF，请上传文件或检查 data/ 目录")
        st.stop()
    
    return pipeline


# ========== 初始化对话状态 ==========
# 初始化对话历史列表（如果不存在）
if "messages" not in st.session_state:
    st.session_state.messages = []

# 初始化 RAG 管道实例（如果不存在）
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = get_rag_pipeline()


# ========== 主界面 ==========
st.title("🎓 校园智能校务助手")
st.caption("基于 RAG 架构，精准回答《学生手册》相关问题")

# 显示对话历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ========== 用户输入与回复逻辑 ==========
# 创建聊天输入框，使用配置中的占位符提示
prompt = st.chat_input("请输入您关于学生手册的疑问，例如：请假流程是什么？")

if prompt:
    # 1. 检查 API Key 是否输入
    if not api_key:
        st.error("⚠️ 请在侧边栏输入 API Key")
        st.stop()
    
    # 2. 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 3. RAG 检索
    with st.spinner("🔍 正在检索相关知识..."):
        rag = st.session_state.rag_pipeline
        # 使用 config.py 中配置的 TOP_K
        results = rag.retrieve(prompt, k=TOP_K)
        context = format_context(results)
    
    # 4. 防幻觉拒绝回答逻辑
    # 如果检索结果为空（所有结果都超过相似度阈值），直接拒绝回答
    if not results:
        with st.chat_message("assistant"):
            st.markdown(REJECT_RESPONSE)
        
        # 保存拒绝回答到对话历史
        st.session_state.messages.append({
            "role": "assistant", 
            "content": REJECT_RESPONSE
        })
        
        # 跳过后续的 LLM 调用
        st.stop()
    
    # 5. 构造系统提示词（防幻觉核心！）
    # 关键修改：要求模型在回答末尾生成标准引用格式：【依据：《广应科学生手册》第X条】
    system_prompt = """你是一位专业的校园校务咨询助手，专门根据《学生手册》回答学生问题。

【回答规则】
1. 你只能基于下方提供的【参考资料】回答问题，严禁编造任何信息
2. 你必须严格遵守参考资料中的内容，不得推测或引用外部知识
3. 如果参考资料中没有相关内容，必须回答："《学生手册》中未查询到相关规定，请咨询辅导员"
4. 回答要简洁、准确、有条理，使用中文
5. 在回答末尾必须标注引用来源，格式：【依据：《广应科学生手册》第X条】

【参考资料】
{context}
"""
    
    # 6. 调用大模型 API
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        try:
            from openai import OpenAI
            
            # 创建 OpenAI 客户端
            client = OpenAI(
                api_key=api_key,
                base_url=BASE_URL_MAP.get(model_option, "https://api.deepseek.com/v1")
            )
            
            # 构建消息列表（包含历史对话上下文）
            api_messages = [
                {"role": "system", "content": system_prompt.format(context=context)}
            ]
            
            # 加入历史对话（排除当前最新的用户消息，因为已经单独添加）
            for msg in st.session_state.messages[:-1]:
                api_messages.append({"role": msg["role"], "content": msg["content"]})
            
            # 添加当前用户消息
            api_messages.append({"role": "user", "content": prompt})
            
            # 流式输出（打字机效果）
            # 使用 config.py 中配置的温度和最大 token 数
            full_response = ""
            stream = client.chat.completions.create(
                model=model_option,
                messages=api_messages,
                stream=True,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS
            )
            
            # 逐块接收并显示流式响应
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    # 在末尾添加光标动画，提升用户体验
                    message_placeholder.markdown(full_response + "▌")
            
            # 移除光标动画，显示最终完整回答
            message_placeholder.markdown(full_response)
            
            # 7. 保存助手回复到对话历史
            st.session_state.messages.append({
                "role": "assistant", 
                "content": full_response
            })
            
            # 8. 依据溯源展示（Expander 组件）
            # 关键修改：展示完整的 metadata（来源文档名 + 页码）
            with st.expander("📚 查看依据溯源"):
                st.markdown("**本次检索到的原始文本片段：**")
                for i, (doc, score) in enumerate(results, 1):
                    # 获取来源文档名（从 metadata 中提取）
                    source = doc.metadata.get('source', '未知来源')
                    
                    # 获取页码信息（从 metadata 中提取）
                    page = doc.metadata.get('page', '未知')
                    
                    # 创建两列布局：左侧显示文本，右侧显示来源和页码
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**片段 {i}** (相似度: {score:.3f})")
                        # 截断过长的文本，最多显示 300 字符
                        st.text(doc.page_content[:300] + "...")
                    with col2:
                        # 显示完整的来源信息
                        st.markdown("**来源信息**")
                        st.markdown(f"📄 文档：{source}")
                        st.markdown(f"📑 页码：第{page}页")
                        
        except Exception as e:
            # 捕获所有异常，显示友好的错误信息
            st.error(f"❌ API 调用失败：{str(e)}")
            st.info("请检查 API Key 是否正确，以及网络连接是否正常")


# ========== 页脚 ==========
st.divider()
st.caption("💡 提示：本系统仅回答《学生手册》范围内的校务问题")