import os
import asyncio
from dotenv import load_dotenv
from pydantic import BaseModel
from agents import Agent, Runner, OpenAIChatCompletionsModel, RunContextWrapper, ModelSettings
from agents.tool import function_tool
from agents.guardrail import input_guardrail, GuardrailFunctionOutput
from agents.run import RunConfig
from openai import OpenAI

# 🔹 Load API key
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_KEY)

# 🔹 Book database
books_db = {
    "Python 101": 3,
    "AI Basics": 0,
    "Data Science Handbook": 5
}

# 🔹 User context
class UserContext(BaseModel):
    name: str
    member_id: str

# 🔹 Guardrail agent
guardrail_agent = Agent(
    name="LibraryGuard",
    model=OpenAIChatCompletionsModel(
        openai_client=openai_client,
        model="gpt-4o-mini"
    ),
    instructions="""
    You are a guardrail for a library assistant.
    If the query is NOT related to books, library timings, or availability,
    respond with: "REJECT".
    Otherwise, respond with: "ALLOW".
    """
)

# 🔹 Input Guardrail function
@input_guardrail
async def library_input_guardrail(ctx, query: str) -> GuardrailFunctionOutput:
    result = await guardrail_agent.run(query=query)
    if "REJECT" in result.output_text:
        return GuardrailFunctionOutput(
            is_tripwire_triggered=True,
            message="❌ Sorry, I can only answer library-related questions."
        )
    return GuardrailFunctionOutput(is_tripwire_triggered=False)

# 🔹 Helper
def is_valid_member(user: UserContext):
    return user.member_id.startswith("LIB")

# 🔹 Tools
@function_tool
def search_book(book_name: str) -> str:
    """Search if a book exists in the library database."""
    if book_name in books_db:
        return f"✅ The book '{book_name}' is available in our library."
    return f"❌ The book '{book_name}' is not found in our library."

@function_tool
def check_availability(user: UserContext, book_name: str) -> str:
    """Check how many copies of a book are available. Only for registered members."""
    if not is_valid_member(user):
        return "🚫 You must be a registered library member to check availability."
    if book_name in books_db:
        return f"📚 We have {books_db[book_name]} copies of '{book_name}' available."
    return f"❌ The book '{book_name}' is not in our library."

@function_tool
def library_timings() -> str:
    """Return library opening and closing hours."""
    return "🕘 The library is open from 9 AM to 8 PM, Monday to Saturday."

# 🔹 Main Library Agent
library_agent = Agent(
    name="LibraryAssistant",
    model=OpenAIChatCompletionsModel(
        openai_client=openai_client,
        model="gpt-4o-mini"
    ),
    model_settings=ModelSettings(temperature=0.3),
    tools=[search_book, check_availability, library_timings],
    dynamic_instructions=[
        lambda ctx: f"Hello {ctx.user.name}, welcome to our library! Always assist them politely."
    ],
    instructions="You are a helpful library assistant. Only answer library-related questions."
)

# 🔹 Main Runner
async def main():
    user = UserContext(name="Zarmain", member_id="LIB123")
    ctx = RunContextWrapper(user=user)

    test_queries = [
        "Search book Python 101",
        "Check availability for AI Basics",
        "What time does the library open?",
        "Tell me a joke"  # ❌ Should be rejected
    ]

    for query in test_queries:
        print(f"\n🔍 Query: {query}")

        result = await Runner.run(
            agent=library_agent,
            user=user,
            input=query,
            run_config=RunConfig(stream=False),
            input_guardrail=library_input_guardrail   # 👈 guardrail yahan lagana hai
        )
        print("💬 Response:", result.output_text)

if __name__ == "__main__":
    asyncio.run(main())
