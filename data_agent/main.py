import asyncio

import dotenv
from agent import root_agent
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types  # For creating message Content/Parts


async def main():
    """Main function to run the agent."""
    dotenv.load_dotenv()
    session_service = InMemorySessionService()
    USER_ID = "test-user"
    runner = Runner(
        session_service=session_service, agent=root_agent, app_name="data-agent"
    )
    session = await session_service.create_session(
        app_name="data-agent", user_id=USER_ID
    )

    print("Agent is ready. Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        print("Agent: ", end="", flush=True)
        content = types.Content(role="user", parts=[types.Part(text=user_input)])
        async for event in runner.run_async(
            session_id=session.id, user_id=USER_ID, new_message=content
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        print(part.text, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    asyncio.run(main())
