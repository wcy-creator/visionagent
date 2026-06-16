"""Use local Ollama model (no API key needed)."""
from visionagent import Agent

agent = Agent(llm_config={
    "provider": "ollama",
    "model": "llava",  # or any vision model
})

response = agent.see("Describe this scene in detail.")
print(response)
agent.camera.close()
