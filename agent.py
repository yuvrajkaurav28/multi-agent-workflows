from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm

# Initialize your model
MODEL = LiteLlm(model="groq/llama-3.3-70b-versatile")

# 1. Define your parallel specialists
cricket_agent = LlmAgent(
    name="cricket_agent",
    model=MODEL,
    instruction="You are a cricket sports analyst. Provide a short summary of recent cricket updates.",
    output_key="cricket_news",
)

weather_agent = LlmAgent(
    name="weather_agent",
    model=MODEL,
    instruction="You are a regional weather expert. Provide a concise global weather outlook.",
    output_key="weather_news",
)

stock_agent = LlmAgent(
    name="stock_agent",
    model=MODEL,
    instruction="You are a financial market analyst. Provide a quick summary of market trends.",
    output_key="stock_news",
)

# 2. Bundle them together into a ParallelAgent
news_fetchers = ParallelAgent(
    name="parallel_news_fetchers",
    sub_agents=[cricket_agent, weather_agent, stock_agent]
)

# 3. Create an agent to compile the parallel outputs
compiler_agent = LlmAgent(
    name="compiler_agent",
    model=MODEL,
    instruction="""You are a news anchor. Take the collected inputs:
    - Cricket: {cricket_news}
    - Weather: {weather_news}
    - Stock Market: {stock_news}
    
    Combine them into a single, beautifully formatted morning briefing report.""",
    output_key="final_report"
)

# 4. Chain the steps sequentially for the UI to execute
root_agent = ParallelAgent(
    name="Parallel_Workflow_Pipeline",
    sub_agents=[news_fetchers, compiler_agent]
)