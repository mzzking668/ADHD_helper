# 第三方依赖

本原型通过 PyPI 依赖以下开源项目，没有复制它们的源代码。

| 项目 | GitHub | 许可证 | 用途 |
|---|---|---|---|
| LangGraph | https://github.com/langchain-ai/langgraph | MIT | 有状态工作流、并行节点、检查点 |
| PydanticAI | https://github.com/pydantic/pydantic-ai | MIT | 结构化 Agent 输出与模型调用 |
| FastAPI | https://github.com/fastapi/fastapi | MIT | 前端调用接口 |
| Uvicorn | https://github.com/encode/uvicorn | BSD-3-Clause | ASGI 服务运行 |

依赖版本固定在 `requirements.txt`，升级时应重新核对许可证、Python 版本和 API 兼容性。

