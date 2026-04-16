from app.agent.agent import build_agent
from langchain.messages import HumanMessage

agent = build_agent()

config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input(">>> ")

    response = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config
    )

    print(response["messages"][-1].content)