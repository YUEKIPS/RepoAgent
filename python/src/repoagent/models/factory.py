"""固定模型注册入口；只创建适配器，会话和账本由调用入口组装。"""

import os
from pathlib import Path

from repoagent.models.chat_completions import ChatCompletionsAdapter
from repoagent.models.config import ModelConfig


def load_model_credential(key_env, env_file=None):
    """Read only the selected variable, without executing or exporting the file."""
    if env_file is None:
        return os.environ.get(key_env, "")
    try:
        content = Path(env_file).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise ValueError("Unable to read the selected model credential file") from None
    matches = []
    for line in content.splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name.strip() == key_env:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            matches.append(value)
    if len(matches) != 1 or not matches[0]:
        raise ValueError("Missing or duplicate selected credential")
    return matches[0]


def create_adapter(config: ModelConfig, *, env_file=None):
    """只按注册协议创建实例，不联网、不加载任意用户模块。"""
    config = ModelConfig.model_validate(config.model_dump())
    key = load_model_credential(config.key_env, env_file)
    if not key.strip():
        raise ValueError(f"{config.key_env} is not configured in the local environment")
    if config.protocol == "chat_completions":
        return ChatCompletionsAdapter(config, api_key=key)
    raise ValueError("Unsupported model protocol")
