"""
VisionAgent - Main Agent Loop
Orchestrates LLM, tools, and memory into a complete visual agent.
"""
import os
import sys
import time
import json
import numpy as np

from .llm import LLM
from .memory import Memory
from .tools import CameraTool, DetectTool, ServoTool, AngleTool


class Agent:
    """
    LLM-powered visual agent.

    Usage:
        agent = Agent(llm_config={"provider": "mimo", "api_key": "sk-xxx"})
        agent.run()                    # Interactive loop
        agent.capture_and_analyze()    # Single frame analysis
    """

    SYSTEM_PROMPT = """You are VisionAgent, a robotic vision assistant.
You can see through a camera, detect objects, control a gimbal, and measure angles.
Analyze what you see and respond concisely.
When asked to track something, describe its position and suggest gimbal movements.
When asked to measure, provide angle estimates in degrees."""

    def __init__(self, llm_config=None, tool_config=None, memory_path=None):
        # LLM
        llm_cfg = llm_config or {}
        self.llm = LLM(
            provider=llm_cfg.get("provider", "openai"),
            api_key=llm_cfg.get("api_key"),
            model=llm_cfg.get("model"),
        )

        # Tools
        tool_cfg = tool_config or {}
        self.camera = CameraTool(tool_cfg.get("camera", {}))
        self.detect = DetectTool(tool_cfg.get("detect", {}))
        self.servo = ServoTool(tool_cfg.get("servo", {}))
        self.angle = AngleTool(tool_cfg.get("angle", {}))

        # Memory
        self.memory = Memory(memory_path)

        # State
        self.running = False
        self.frame_count = 0
        self._last_frame = None

    def see(self, prompt=None):
        """Capture frame and ask LLM to analyze it."""
        frame = self.camera.capture()
        if frame is None:
            return "Camera not available"

        self._last_frame = frame
        self.frame_count += 1

        # Local detection
        detection = self.detect.find(frame)
        detection_info = ""
        if detection:
            cx, cy, area = detection
            h, w = frame.shape[:2]
            rel_x = cx / w
            rel_y = cy / h
            position = "left" if rel_x < 0.4 else "right" if rel_x > 0.6 else "center"
            vert = "top" if rel_y < 0.4 else "bottom" if rel_y > 0.6 else "middle"
            detection_info = ("Object detected at pixel (%d, %d), area=%d. "
                              "Position: %s %s of frame. " % (cx, cy, area, vert, position))

        angle = self.angle.measure(frame)
        angle_info = ""
        if angle:
            angle_info = "Measured angle: %.1f degrees. " % angle

        # LLM analysis
        if prompt is None:
            prompt = "Describe what you see in this camera frame. Be concise."
        full_prompt = detection_info + angle_info + "\n\nUser question: " + prompt

        response = self.llm.vision(full_prompt, frame, system=self.SYSTEM_PROMPT)

        # Store in memory
        self.memory.remember(
            "Frame #%d: %s | Detection: %s | Angle: %s" % (
                self.frame_count, prompt[:50],
                "(%d,%d)" % detection[:2] if detection else "none",
                "%.1f" % angle if angle else "N/A"
            ),
            tags=["vision", "analysis"]
        )

        return response

    def capture_and_analyze(self, prompt=None):
        """Single capture + analysis (no tracking loop)."""
        return self.see(prompt)

    def track(self, duration=10, fps=5):
        """Track detected object for N seconds."""
        self.servo.center()
        interval = 1.0 / fps
        tracked = 0

        print("[Agent] Tracking for %ds..." % duration)
        t0 = time.time()

        while time.time() - t0 < duration:
            frame = self.camera.capture()
            if frame is None:
                time.sleep(0.01)
                continue

            result = self.detect.find(frame)
            if result:
                cx, cy, area = result
                err_x = cx - 320
                err_y = cy - 240

                if abs(err_x) > 20 or abs(err_y) > 20:
                    dpan = 0.05 * err_x
                    dtilt = 0.05 * err_y
                    self.servo.nudge(dpan, dtilt)
                    tracked += 1

            time.sleep(interval)

        self.servo.center()
        self.memory.remember("Tracked for %ds, corrected %d times" % (duration, tracked),
                             tags=["tracking"])
        return tracked

    def scan(self):
        """Scan environment by rotating gimbal."""
        print("[Agent] Scanning...")
        best = None
        best_area = 0

        for pan in range(-30, 31, 10):
            for tilt in range(10, 41, 10):
                self.servo.move(pan, tilt)
                time.sleep(0.2)
                frame = self.camera.capture()
                if frame is None:
                    continue
                result = self.detect.find(frame)
                if result and result[2] > best_area:
                    best = (pan, tilt, result)
                    best_area = result[2]

        if best:
            self.servo.move(best[0], best[1])
            self.memory.remember("Scan found object at pan=%d tilt=%d" % (best[0], best[1]),
                                 tags=["scan"])
            return best
        return None

    def ask(self, question):
        """Ask LLM about what it knows (uses memory)."""
        memories = self.memory.search(question, limit=5)
        context = "\n".join(["- %s (%s)" % (m["content"], m["type"]) for m in memories])
        prompt = "Based on my observations:\n%s\n\nQuestion: %s" % (context, question)
        return self.llm.chat(prompt, system=self.SYSTEM_PROMPT)

    def remember(self, fact):
        """Store a fact in long-term memory."""
        self.memory.know(fact, source="user")

    def status(self):
        return {
            "camera": self.camera.is_open(),
            "servo": self.servo.query(),
            "frame_count": self.frame_count,
            "memory": self.memory.stats(),
            "llm": "%s/%s" % (self.llm.provider, self.llm.model),
        }

    def run(self):
        """Interactive CLI loop."""
        print("\n=== VisionAgent v1.0 ===")
        print("Commands: see, track, scan, ask, status, quit\n")

        self.running = True
        while self.running:
            try:
                cmd = input("VisionAgent> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break

            if cmd == "quit" or cmd == "exit":
                break
            elif cmd == "see":
                prompt = input("What to look for? (Enter=default): ").strip()
                response = self.see(prompt or None)
                print("\n[VisionAgent]:", response, "\n")
            elif cmd == "track":
                dur = input("Duration in seconds (default=10): ").strip()
                n = self.track(int(dur) if dur else 10)
                print("Tracked %d corrections\n" % n)
            elif cmd == "scan":
                result = self.scan()
                if result:
                    print("Found at pan=%d tilt=%d\n" % (result[0], result[1]))
                else:
                    print("Nothing found\n")
            elif cmd == "ask":
                q = input("Question: ").strip()
                if q:
                    print("\n[VisionAgent]:", self.ask(q), "\n")
            elif cmd == "remember":
                fact = input("Fact to remember: ").strip()
                if fact:
                    self.remember(fact)
                    print("Remembered!\n")
            elif cmd == "status":
                print(json.dumps(self.status(), indent=2), "\n")
            else:
                print("Unknown command. Use: see, track, scan, ask, remember, status, quit")

        self.running = False
        self.camera.close()
        self.servo.close()
        print("[Agent] Goodbye!")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VisionAgent - LLM Visual Agent")
    parser.add_argument("--provider", default="openai", help="LLM provider")
    parser.add_argument("--api-key", help="API key")
    parser.add_argument("--model", help="Model name")
    parser.add_argument("--see", help="Single capture + analyze")
    parser.add_argument("--track", type=int, help="Track for N seconds")
    parser.add_argument("--scan", action="store_true", help="Scan environment")
    args = parser.parse_args()

    llm_cfg = {"provider": args.provider}
    if args.api_key:
        llm_cfg["api_key"] = args.api_key
    if args.model:
        llm_cfg["model"] = args.model

    agent = Agent(llm_config=llm_cfg)

    if args.see:
        print(agent.see(args.see))
    elif args.track:
        agent.track(args.track)
    elif args.scan:
        agent.scan()
    else:
        agent.run()


if __name__ == "__main__":
    main()
