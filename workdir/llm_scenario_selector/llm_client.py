# -*- coding: utf-8 -*-
"""
Qwen LLM 客户端模块 - 阿里云 DashScope / Qwen API 接入

支持两种调用方式:
1. OpenAI 兼容模式 (推荐) - 使用 openai SDK
2. DashScope SDK 模式 - 使用 dashscope SDK

使用方法:
    # 方式1: OpenAI 兼容模式 (推荐)
    client = QwenClient(api_key="your-dashscope-api-key")
    response = client.chat("帮我选择一个对抗场景")
    
    # 方式2: DashScope SDK 模式
    client = QwenClient(api_key="your-api-key", use_dashscope_sdk=True)
    response = client.chat("帮我选择一个对抗场景")
    
    # 自动从环境变量创建
    client = QwenClient.create_from_env()

环境变量:
    DASHSCOPE_API_KEY  - DashScope API 密钥
    QWEN_MODEL         - 模型名称 (默认: qwen-plus)
    QWEN_BASE_URL      - 自定义 API 地址 (可选)
"""

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


# ============================================================================
# 自动加载 .env 文件
# ============================================================================

def _load_env_file():
    """自动加载 .env 文件"""
    # 查找 .env 文件位置
    env_paths = [
        Path(__file__).parent / ".env",  # 模块目录下的 .env
        Path.cwd() / ".env",  # 当前工作目录
    ]
    
    for env_path in env_paths:
        if env_path.exists():
            try:
                with open(env_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        # 跳过空行和注释
                        if not line or line.startswith('#'):
                            continue
                        # 解析 KEY=VALUE
                        if '=' in line:
                            key, value = line.split('=', 1)
                            key = key.strip()
                            value = value.strip()
                            # 移除引号
                            if value.startswith('"') and value.endswith('"'):
                                value = value[1:-1]
                            elif value.startswith("'") and value.endswith("'"):
                                value = value[1:-1]
                            # 只设置未定义的环境变量
                            if key not in os.environ:
                                os.environ[key] = value
                logger.debug(f"已加载环境变量文件: {env_path}")
                return True
            except Exception as e:
                logger.warning(f"加载 .env 文件失败: {e}")
    return False

# 模块加载时自动加载 .env
_load_env_file()


# ============================================================================
# Qwen 模型配置
# ============================================================================

# 可用模型列表
QWEN_MODELS = {
    # Qwen3 系列 (最新)
    "qwen3-235b-a22b": "Qwen3 235B 旗舰模型",
    "qwen3-32b": "Qwen3 32B 模型",
    "qwen3-30b-a3b": "Qwen3 30B 模型",
    
    # 主力模型 (推荐)
    "qwen-max": "Qwen 旗舰模型，效果最好",
    "qwen-max-latest": "Qwen 旗舰模型最新版",
    "qwen-plus": "Qwen Plus 模型，性价比高 (推荐)",
    "qwen-plus-latest": "Qwen Plus 最新版",
    "qwen-turbo": "Qwen Turbo 模型，速度快",
    "qwen-turbo-latest": "Qwen Turbo 最新版",
    
    # 推理模型
    "qwq-32b": "QwQ 32B 推理模型",
    "qwq-32b-preview": "QwQ 32B 预览版",
    
    # 视觉模型
    "qwen-vl-plus": "Qwen 视觉语言模型 Plus",
    "qwen-vl-max": "Qwen 视觉语言模型 Max",
}

# 默认模型
DEFAULT_MODEL = "qwen-plus"

# API 端点
DASHSCOPE_ENDPOINTS = {
    "china": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "singapore": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "default": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class LLMResponse:
    """LLM 响应数据类"""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    raw_response: Optional[Any] = None
    
    def to_dict(self) -> Dict:
        return {
            "content": self.content,
            "model": self.model,
            "usage": self.usage
        }


# ============================================================================
# Qwen 客户端
# ============================================================================

class QwenClient:
    """
    Qwen API 客户端
    
    支持 OpenAI 兼容模式和 DashScope SDK 两种调用方式。
    推荐使用 OpenAI 兼容模式，因为它更稳定且不需要额外安装 dashscope 包。
    """
    
    def __init__(self, 
                 api_key: str,
                 model: str = DEFAULT_MODEL,
                 base_url: Optional[str] = None,
                 region: str = "china",
                 use_dashscope_sdk: bool = False):
        """
        初始化 Qwen 客户端
        
        Args:
            api_key: DashScope API 密钥
            model: 模型名称 (默认: qwen-plus)
            base_url: 自定义 API 地址 (可选)
            region: API 区域 ("china", "singapore")
            use_dashscope_sdk: 是否使用 DashScope SDK (默认使用 OpenAI 兼容模式)
        """
        self.api_key = api_key
        self.model = model
        self.use_dashscope_sdk = use_dashscope_sdk
        
        # 确定 base_url
        if base_url:
            self.base_url = base_url
        else:
            self.base_url = DASHSCOPE_ENDPOINTS.get(region, DASHSCOPE_ENDPOINTS["default"])
        
        self._client = None
        
        logger.info(f"Qwen 客户端初始化: model={model}, base_url={self.base_url}")
    
    def _get_openai_client(self):
        """获取 OpenAI 兼容客户端 (懒加载)"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url
                )
            except ImportError:
                raise ImportError(
                    "请安装 openai 包: pip install openai\n"
                    "或使用 DashScope SDK: pip install dashscope"
                )
        return self._client
    
    def chat(self,
             message: str,
             system_prompt: Optional[str] = None,
             temperature: float = 0.7,
             max_tokens: int = 2048,
             enable_thinking: bool = False) -> LLMResponse:
        """
        发送聊天请求
        
        Args:
            message: 用户消息
            system_prompt: 系统提示词 (可选)
            temperature: 生成温度 (0-2)
            max_tokens: 最大生成 token 数
            enable_thinking: 是否启用思考模式 (仅 Qwen3 支持)
            
        Returns:
            LLMResponse: LLM 响应
        """
        if self.use_dashscope_sdk:
            return self._chat_dashscope(message, system_prompt, temperature, max_tokens)
        else:
            return self._chat_openai_compatible(message, system_prompt, temperature, max_tokens, enable_thinking)
    
    def _chat_openai_compatible(self,
                                 message: str,
                                 system_prompt: Optional[str] = None,
                                 temperature: float = 0.7,
                                 max_tokens: int = 2048,
                                 enable_thinking: bool = False) -> LLMResponse:
        """使用 OpenAI 兼容模式调用"""
        client = self._get_openai_client()
        
        # 构建消息列表
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})
        
        try:
            # 构建请求参数
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            
            # Qwen3 需要显式禁用 thinking 模式（非流式调用）
            if self.model.startswith("qwen3"):
                if enable_thinking:
                    # 流式调用才支持 thinking 模式
                    kwargs["extra_body"] = {"enable_thinking": True}
                else:
                    # 非流式调用需要显式禁用
                    kwargs["extra_body"] = {"enable_thinking": False}
            
            response = client.chat.completions.create(**kwargs)
            
            # 提取响应内容
            content = response.choices[0].message.content
            
            # 处理思考模式的输出
            if enable_thinking and hasattr(response.choices[0].message, 'reasoning_content'):
                reasoning = response.choices[0].message.reasoning_content
                if reasoning:
                    logger.debug(f"思考过程: {reasoning}")
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                } if response.usage else None,
                raw_response=response
            )
            
        except Exception as e:
            logger.error(f"Qwen API 调用失败: {e}")
            raise
    
    def _chat_dashscope(self,
                        message: str,
                        system_prompt: Optional[str] = None,
                        temperature: float = 0.7,
                        max_tokens: int = 2048) -> LLMResponse:
        """使用 DashScope SDK 调用"""
        try:
            import dashscope
            from dashscope import Generation
        except ImportError:
            raise ImportError("请安装 dashscope 包: pip install dashscope")
        
        # 设置 API Key
        dashscope.api_key = self.api_key
        
        # 构建消息列表
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format="message"
            )
            
            if response.status_code != 200:
                raise Exception(f"DashScope API 错误: {response.code} - {response.message}")
            
            content = response.output.choices[0].message.content
            
            return LLMResponse(
                content=content,
                model=self.model,
                usage={
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.input_tokens + response.usage.output_tokens
                } if response.usage else None,
                raw_response=response
            )
            
        except Exception as e:
            logger.error(f"DashScope API 调用失败: {e}")
            raise
    
    def chat_stream(self,
                    message: str,
                    system_prompt: Optional[str] = None,
                    temperature: float = 0.7,
                    max_tokens: int = 2048):
        """
        流式聊天请求
        
        Args:
            message: 用户消息
            system_prompt: 系统提示词
            temperature: 生成温度
            max_tokens: 最大 token 数
            
        Yields:
            str: 流式响应内容片段
        """
        client = self._get_openai_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})
        
        try:
            stream = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Qwen 流式 API 调用失败: {e}")
            raise
    
    @classmethod
    def create_from_env(cls, model: Optional[str] = None) -> 'QwenClient':
        """
        从环境变量创建客户端
        
        Args:
            model: 模型名称覆盖（优先于环境变量 QWEN_MODEL）
        
        环境变量:
            DASHSCOPE_API_KEY - API 密钥 (必需)
            QWEN_MODEL        - 模型名称 (默认: qwen-plus)
            QWEN_BASE_URL     - 自定义 API 地址 (可选)
            QWEN_REGION       - 区域 (china/singapore, 默认: china)
            QWEN_USE_SDK      - 是否使用 DashScope SDK (默认: false)
        """
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError(
                "未找到 DashScope API 密钥。请设置环境变量:\n"
                "  export DASHSCOPE_API_KEY='your-api-key'\n\n"
                "获取 API Key: https://dashscope.console.aliyun.com/apiKey"
            )
        
        resolved_model = model or os.getenv("QWEN_MODEL", DEFAULT_MODEL)
        
        return cls(
            api_key=api_key,
            model=resolved_model,
            base_url=os.getenv("QWEN_BASE_URL"),
            region=os.getenv("QWEN_REGION", "china"),
            use_dashscope_sdk=os.getenv("QWEN_USE_SDK", "").lower() == "true"
        )
    
    @staticmethod
    def list_models() -> Dict[str, str]:
        """列出可用的 Qwen 模型"""
        return QWEN_MODELS.copy()


# ============================================================================
# 便捷函数
# ============================================================================

def create_qwen_client(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None
) -> QwenClient:
    """
    创建 Qwen 客户端的便捷函数
    
    Args:
        api_key: API 密钥 (不提供则从环境变量读取)
        model: 模型名称
        base_url: 自定义 API 地址
        
    Returns:
        QwenClient: Qwen 客户端实例
    """
    if api_key is None:
        return QwenClient.create_from_env()
    
    return QwenClient(
        api_key=api_key,
        model=model or DEFAULT_MODEL,
        base_url=base_url
    )


# 保持向后兼容的别名
LLMClient = QwenClient
