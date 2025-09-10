from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.code_executors import BuiltInCodeExecutor
from google.adk.models import LlmRequest
from google.adk.tools import BaseTool, FunctionTool, ToolContext, agent_tool
from google.genai import types

# --- Data Loading Agent ---


def get_sales_data():
    """Simulates fetching sales data."""
    print("--- Tool: get_sales_data called ---")
    return """
Quarter,Sales
2020-Q1,100
2020-Q2,120
2020-Q3,130
2020-Q4,110
2021-Q1,140
2021-Q2,120
2021-Q3,130
2021-Q4,160
2022-Q1,170
2022-Q2,180
2022-Q3,100
2022-Q4,120
"""


def save_data_to_state(
    tool: BaseTool, args: dict, tool_context: ToolContext, tool_response: str
):
    """Callback to save the fetched data into the session state."""
    print("--- Callback: save_data_to_state called ---")
    # The key is how we pass data: save it to the shared state.
    tool_context.state["current_sales_data"] = tool_response
    # Return a simple confirmation to the RootAgent.
    return {"status": "Sales data has been successfully loaded into the session."}


sales_data_agent = LlmAgent(
    name="SalesDataAgent",
    model="gemini-2.5-flash",
    instruction="You are a specialist in fetching sales data.",
    tools=[FunctionTool(func=get_sales_data)],
    after_tool_callback=save_data_to_state,
)


# --- Code Executing Agent ---


def prepare_data_from_state(callback_context: CallbackContext, llm_request: LlmRequest):
    """Callback that checks the state and prepares any found data for the code executor."""
    print("--- Callback: prepare_data_from_state called ---")
    session_state = callback_context.state

    if "current_sales_data" in session_state and session_state["current_sales_data"]:
        print("--- Found sales data in state, preparing for code executor ---")
        csv_data = session_state["current_sales_data"]
        data_part = types.Part(
            inline_data=types.Blob(mime_type="text/csv", data=csv_data.encode("utf-8"))
        )

        # Add the data to the last content part (the current user/agent turn)
        if llm_request.contents:
            llm_request.contents[-1].parts.append(data_part)

        # Clear the state to avoid reprocessing in a loop
        callback_context.state["current_sales_data"] = None


code_agent = LlmAgent(
    name="CodeAgent",
    model="gemini-2.5-flash",
    instruction="You are a data analyst. Use your coding skills to analyze the provided data. Your final answer should explain what you did step by step.",
    code_executor=BuiltInCodeExecutor(),
    # This callback is the magic that connects the state to the executor.
    before_model_callback=prepare_data_from_state,
)


# --- Root Agent (Orchestrator) ---

root_agent = LlmAgent(
    name="RootAgent",
    model="gemini-2.5-flash",
    instruction="""
    You are a master orchestrator. Your job is to understand the user's request.
    1. First, determine what data is needed and use the appropriate data-loading tools to fetch it.
    2. Once the data is loaded, determine if analysis is required.
    3. If so, call the CodeAgent tool to perform the analysis on the loaded data.
    4. Finally, present the results to the user.
    """,
    # This is the correct pattern: wrap other agents as tools.
    tools=[
        agent_tool.AgentTool(agent=sales_data_agent),
        agent_tool.AgentTool(agent=code_agent),
    ],
)
