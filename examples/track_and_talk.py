"""Track objects and chat about what you see."""
from visionagent import Agent

agent = Agent(llm_config={"provider": "mimo", "api_key": "sk-xxx"})

# Scan environment
result = agent.scan()
if result:
    print("Found at pan=%d tilt=%d" % (result[0], result[1]))

# Track for 10 seconds
n = agent.track(duration=10)
print("Tracked %d corrections" % n)

# Ask about observations
print(agent.ask("What did I just see?"))
print(agent.ask("Where was the object positioned?"))

agent.camera.close()
