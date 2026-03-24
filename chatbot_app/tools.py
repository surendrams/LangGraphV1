from langchain.agents import tool

@tool
def get_user_info(user_name: str) -> str:
    """Fetch user data based on name."""
    return f"{user_name} is a premium customer with 5 active projects"
