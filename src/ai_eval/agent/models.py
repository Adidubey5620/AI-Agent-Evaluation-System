from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()


class _ChatHuggingFace(ChatHuggingFace):
    def bind_tools(self, tools, **kwargs):
        kwargs.pop("tool_choice", None)
        return super().bind_tools(tools, **kwargs)


model = _ChatHuggingFace(
    llm=HuggingFaceEndpoint(repo_id="zai-org/GLM-5.4")
)