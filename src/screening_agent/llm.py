"""Single place that knows which LLM provider is in use.

The rest of the code only sees LangChain's BaseChatModel interface, so switching
between OpenAI and AWS Bedrock is a configuration change, not a code change.
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from screening_agent.config import Settings


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        # Reads OPENAI_API_KEY from the environment.
        return init_chat_model(
            settings.llm_model,
            model_provider="openai",
            temperature=0,
            timeout=60,  # the SDK default is 10 minutes; Bedrock's client already uses 60 s
        )

    if settings.llm_provider == "bedrock":
        # Uses the Bedrock Converse API, which gives the same request/response shape
        # (messages, tool calls) for every model family hosted on Bedrock.
        # Credentials come from the standard AWS chain (AWS_PROFILE, SSO, IAM role...).
        return init_chat_model(
            settings.llm_model,
            model_provider="bedrock_converse",
            region_name=settings.aws_region,
            temperature=0,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
