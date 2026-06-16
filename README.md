<div align="center">

# VisionAgent

**LLM-Powered Visual Agent Framework**

Connect cameras, detectors, and actuators to any LLM with 3 lines of code.

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-00ff88?style=flat-square)](LICENSE)
[![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20MiMo%20%7C%20Ollama%20%7C%20Claude-FF6B6B?style=flat-square)]()

</div>

---

## What is VisionAgent?

VisionAgent lets you **talk to your camera**. Ask it what it sees, track objects, measure angles — all through natural language powered by LLMs.

```python
from visionagent import Agent

agent = Agent(llm_config={"provider": "openai", "api_key": "sk-xxx"})

# See and understand
response = agent.see("What objects do you see?")
print(response)  # "I see a red surgical clip at center frame..."

# Track objects
agent.track(duration=10)

# Ask questions about what you saw
print(agent.ask("Where was the object positioned?"))
```

## Features

| Feature | Description |
|---------|-------------|
| **Multi-LLM** | OpenAI, MiMo, Ollama (local), Claude — switch with one param |
| **Vision** | Camera capture + LLM image analysis in one call |
| **Tracking** | PID-based gimbal tracking with detection |
| **Memory** | Episodic (events) + Semantic (facts) with SQLite |
| **Tools** | Camera, Detector, Servo, Angle — auto-detect hardware |
| **CLI** | Interactive terminal mode for debugging |
| **Emulator** | Full testing without any hardware |

## Installation

```bash
# Basic (no hardware)
pip install visionagent

# With hardware support (Raspberry Pi)
pip install visionagent[hardware]

# Dev
git clone https://github.com/wcy-creator/visionagent
cd visionagent
pip install -e ".[dev]"
pytest tests/ -v
```

## Quick Start

### 1. See Through the Camera
```python
from visionagent import Agent

agent = Agent(llm_config={"provider": "openai", "api_key": "sk-xxx"})
print(agent.see("What do you see?"))
```

### 2. Track Objects
```python
agent.track(duration=10)  # Track for 10 seconds
```

### 3. Ask Questions
```python
print(agent.ask("What did I see in the last minute?"))
print(agent.ask("Where was the object positioned?"))
```

### 4. Remember Facts
```python
agent.remember("The red object is a surgical clip")
print(agent.ask("What is the red object?"))
# "The red object is a surgical clip, as you noted earlier."
```

## Supported LLM Providers

| Provider | Model | API Key | Notes |
|----------|-------|---------|-------|
| **OpenAI** | GPT-4o | `OPENAI_API_KEY` | Best vision quality |
| **MiMo** | mimo-v2-omni | Xiaomi API | Chinese-optimized |
| **Ollama** | llava, etc | None (local) | Free, runs offline |
| **Claude** | Claude Sonnet | Anthropic API | Strong analysis |

```python
# OpenAI
agent = Agent(llm_config={"provider": "openai", "api_key": "sk-xxx"})

# MiMo (Xiaomi)
agent = Agent(llm_config={"provider": "mimo", "api_key": "sk-xxx"})

# Ollama (local, free)
agent = Agent(llm_config={"provider": "ollama", "model": "llava"})

# Claude
agent = Agent(llm_config={"provider": "claude", "api_key": "sk-ant-xxx"})
```

## Interactive CLI

```bash
# Start interactive mode
visionagent --provider openai --api-key sk-xxx

# Or single commands
visionagent --see "Describe this scene"
visionagent --track 10
visionagent --scan
```

```
=== VisionAgent v1.0 ===
Commands: see, track, scan, ask, status, quit

VisionAgent> see
What to look for? (Enter=default): any red objects
[VisionAgent]: I see a red object at the center of the frame...

VisionAgent> ask
Question: what did I just see?
[VisionAgent]: You asked about red objects. I found one at center frame...

VisionAgent> status
{"camera": true, "servo": [0, 0], "frame_count": 15, ...}
```

## Memory System

VisionAgent has two memory zones:

### Episodic (short-term)
Auto-expires after 14 days. Stores events and observations.
```python
agent.memory.remember("Found red target at center", tags=["detection"])
agent.memory.recent(n=5)  # Last 5 memories
```

### Semantic (long-term)
Permanent, deduplicated facts.
```python
agent.memory.know("Pi IP is 10.93.111.126", source="config")
agent.memory.facts()  # All stored facts
```

## Architecture

```
┌──────────────────────────────────────────────┐
│               VisionAgent                    │
├──────────┬──────────┬──────────┬─────────────┤
│   LLM    │  Memory  │  Tools   │    CLI      │
│ OpenAI   │ Episodic │ Camera   │ Interactive │
│ MiMo     │ Semantic │ Detect   │ Single-shot │
│ Ollama   │ SQLite   │ Servo    │             │
│ Claude   │          │ Angle    │             │
└──────────┴──────────┴──────────┴─────────────┘
```

## Project Structure

```
visionagent/
├── visionagent/
│   ├── __init__.py      # Package entry
│   ├── agent.py         # Main agent loop
│   ├── llm.py           # Multi-provider LLM client
│   ├── memory.py        # Episodic + semantic memory
│   └── tools.py         # Camera, Detect, Servo, Angle
├── examples/
│   ├── quick_start.py   # 5-line demo
│   ├── track_and_talk.py
│   └── ollama_local.py
├── tests/
│   └── test_all.py      # 16 tests
├── pyproject.toml
└── README.md
```

## Use Cases

| Application | How VisionAgent Helps |
|-------------|----------------------|
| **Robotics** | LLM interprets camera feed, decides actions |
| **Surveillance** | Natural language queries on camera footage |
| **Education** | Teach AI + robotics with conversational interface |
| **Prototyping** | Quickly test vision ideas without ML expertise |
| **Surgery** | AI-assisted instrument tracking and measurement |

## Related Projects

- **[PiGimbal](https://github.com/wcy-creator/pigimbal)** — Smart gimbal control library (PID + Kalman)
- **[MedVision](https://github.com/wcy-creator/medvision)** — Surgical instrument tracking system

## License

MIT License

## Author

**W-cy** — Robotics engineer building intelligent robotic systems.

- GitHub: [@wcy-creator](https://github.com/wcy-creator)
- Projects: [MedVision](https://github.com/wcy-creator/medvision) | [PiGimbal](https://github.com/wcy-creator/pigimbal)

---

If you find VisionAgent useful, please give it a ⭐!
