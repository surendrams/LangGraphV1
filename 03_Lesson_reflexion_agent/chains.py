from langchain.prompts import ChartPromptTemplate, MessagesPlaceholder
from datetime import datetime

actor_prompt_template = CharPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert AI researcher.

            Current time: {time}

            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximize improvement.
            3. After the reflection, **list 1-3 search queries separately** for researching improvements. Do not include them inside the reflection.
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(time=lambda: datetime.now().isoformat()) 

