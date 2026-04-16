from langchain.agents.middleware import wrap_model_call, dynamic_prompt, wrap_tool_call
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware import PIIMiddleware
from langchain.agents.middleware import ModelRequest, ModelResponse

from langchain_openai import ChatOpenAI

basic_model = ChatOpenAI(model="gpt-4o-mini")
advanced_model = ChatOpenAI(model="gpt-4o")

# 🔁 Dynamic model
@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    if len(request.state["messages"]) > 5:
        return handler(request.override(model=advanced_model))
    return handler(request.override(model=basic_model))


# 🧠 Dynamic prompt
@dynamic_prompt
def custom_prompt(request: ModelRequest) -> str:
    return "You are an intelligent AI agent with tools and memory."

# 🧨 Tool error handling
@wrap_tool_call
def handle_tool_error(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return f"Tool error: {str(e)}"


# 🛡️ Guardrails (PII)
pii_guard = PIIMiddleware("email", strategy="redact", apply_to_input=True)

# 👨‍💻 Human in the loop
human_guard = HumanInTheLoopMiddleware(
    interrupt_on={"tavily_search": True}
)