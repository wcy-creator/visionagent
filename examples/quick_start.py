"""VisionAgent Quick Start - 5 lines to see and think."""
from visionagent import Agent

agent = Agent(llm_config={"provider": "openai", "api_key": "sk-xxx"})
response = agent.see("What objects do you see?")
print(response)
agent.camera.close()
