from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.tools import TavilySearchResults
from datetime import datetime 

load_dotenv()

@tool
def get_system_datetime(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.now().strftime(format)

search_tool = TavilySearchResults(search_depth="basic")

model = ChatOpenAI(model="gpt-4")

tools = [search_tool, get_system_datetime]

agent = create_agent(
    model,
    tools=tools,
)

result = agent.invoke({"messages": ["When was India got independence from British rule"]})
print(result)
#print(agent.invoke("What is the capital of India"))

#print(agent.invoke("When was India got independence from British rule"))
#print(agent.invoke("When was SpaceX's last launch and how many days ago was that from this instant"))

