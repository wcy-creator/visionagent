"""VisionAgent test suite - all tests use emulators (no hardware needed)."""
import sys, os, time, json, tempfile, numpy as np, pytest
sys.path.insert(0, ".")

# Mock LLM for tests (no real API calls)
class MockLLM:
    def __init__(self):
        self.history = []
        self.provider = "mock"
        self.model = "mock-v1"
    def chat(self, msg, **kw):
        self.history.append(msg)
        return "Mock response to: %s" % msg
    def vision(self, prompt, img, **kw):
        self.history.append(prompt)
        return "Mock vision: saw %s" % str(img.shape)
    def clear_history(self):
        self.history = []

from visionagent.memory import Memory
from visionagent.tools import CameraTool, DetectTool, ServoTool, AngleTool


# ── Memory Tests ──

def test_memory_remember():
    db = tempfile.mktemp(suffix=".db")
    mem = Memory(db)
    mem.remember("Test event", tags=["test"])
    results = mem.search("Test")
    assert len(results) == 1
    assert results[0]["type"] == "episodic"
    assert "Test event" in results[0]["content"]
    os.unlink(db)

def test_memory_know():
    db = tempfile.mktemp(suffix=".db")
    mem = Memory(db)
    mem.know("Pi IP is 10.93.111.126", source="config")
    mem.know("Pi IP is 10.93.111.126", source="config")  # duplicate
    facts = mem.facts()
    assert len(facts) == 1  # deduplicated
    assert "10.93.111.126" in facts[0]["content"]
    os.unlink(db)

def test_memory_search():
    db = tempfile.mktemp(suffix=".db")
    mem = Memory(db)
    mem.remember("Found red target at center")
    mem.remember("Camera disconnected")
    mem.know("Red target is a surgical clip")
    results = mem.search("red")
    assert len(results) >= 2
    os.unlink(db)

def test_memory_cleanup():
    db = tempfile.mktemp(suffix=".db")
    mem = Memory(db)
    mem.remember("Old event", ttl_days=0)  # expired immediately
    time.sleep(0.1)
    mem.cleanup()
    recent = mem.recent()
    assert len(recent) == 0
    os.unlink(db)

def test_memory_stats():
    db = tempfile.mktemp(suffix=".db")
    mem = Memory(db)
    mem.remember("Event 1")
    mem.remember("Event 2")
    mem.know("Fact 1")
    stats = mem.stats()
    assert stats["episodic"] == 2
    assert stats["semantic"] == 1
    os.unlink(db)


# ── DetectTool Tests ──

def test_detect_red():
    det = DetectTool({"lower": [0, 100, 100], "upper": [10, 255, 255]})
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2 = __import__("cv2")
    cv2.circle(img, (320, 240), 40, (0, 0, 200), -1)
    result = det.find(img)
    assert result is not None
    cx, cy, area = result
    assert abs(cx - 320) < 20

def test_detect_none():
    det = DetectTool({"lower": [0, 100, 100], "upper": [10, 255, 255]})
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    result = det.find(img)
    assert result is None


# ── ServoTool Tests ──

def test_servo_move():
    s = ServoTool()
    s.move(pan=30, tilt=15)
    assert s.query() == (30, 15)

def test_servo_clamp():
    s = ServoTool()
    s.move(pan=200)
    assert s.query()[0] == 90  # clamped

def test_servo_nudge():
    s = ServoTool()
    s.move(pan=0, tilt=0)
    s.nudge(10, 5)
    assert s.query() == (10, 5)

def test_servo_center():
    s = ServoTool()
    s.move(pan=30, tilt=20)
    s.center()
    assert s.query() == (0, 0)


# ── CameraTool Tests ──

def test_camera_capture():
    cam = CameraTool()
    frame = cam.capture()
    assert frame is not None
    assert frame.shape == (480, 640, 3)
    cam.close()


# ── AngleTool Tests ──

def test_angle_no_crash():
    angle = AngleTool()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    result = angle.measure(img)
    # May return None for empty image, that's OK
    print("  angle: %s (OK)" % result)


# ── Integration Test (Mock LLM) ──

def test_agent_status():
    from visionagent.agent import Agent
    # Create agent with mock LLM
    agent = Agent.__new__(Agent)
    agent.llm = MockLLM()
    agent.camera = CameraTool()
    agent.detect = DetectTool()
    agent.servo = ServoTool()
    agent.angle = AngleTool()
    agent.memory = Memory(tempfile.mktemp(suffix=".db"))
    agent.frame_count = 0

    status = agent.status()
    assert "camera" in status
    assert "servo" in status
    assert "llm" in status
    print("  agent_status:", json.dumps(status, indent=2))
    agent.camera.close()


def test_agent_ask():
    from visionagent.agent import Agent
    agent = Agent.__new__(Agent)
    agent.llm = MockLLM()
    agent.camera = CameraTool()
    agent.detect = DetectTool()
    agent.servo = ServoTool()
    agent.angle = AngleTool()
    agent.memory = Memory(tempfile.mktemp(suffix=".db"))
    agent.frame_count = 0

    agent.memory.know("Red target detected at center")
    response = agent.ask("What did I see?")
    assert "Mock response" in response
    print("  agent_ask:", response[:60])
    agent.camera.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
