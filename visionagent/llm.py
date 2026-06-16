"""
Multi-provider LLM client: OpenAI / MiMo / Ollama / Claude.
Unified API with streaming and function calling.
"""
import json
import os
import time
import base64
import requests


class LLM:
    """
    Unified LLM client supporting multiple providers.

    Usage:
        llm = LLM(provider="mimo", api_key="sk-xxx")
        reply = llm.chat("What do you see?")
        reply = llm.vision("Describe this image", image_bgr)
    """

    PROVIDERS = {
        "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
        "mimo":   {"base_url": "https://api.xiaomimimo.com/v1", "model": "mimo-v2-omni"},
        "ollama": {"base_url": "http://localhost:11434/v1", "model": "llava"},
        "claude": {"base_url": "https://api.anthropic.com/v1", "model": "claude-sonnet-4-20250514"},
    }

    def __init__(self, provider="openai", api_key=None, model=None,
                 base_url=None, max_tokens=1024, temperature=0.7):
        if provider not in self.PROVIDERS:
            raise ValueError("Unknown provider: %s (available: %s)" %
                             (provider, list(self.PROVIDERS.keys())))

        cfg = self.PROVIDERS[provider]
        self.provider = provider
        self.base_url = base_url or cfg["base_url"]
        self.model = model or cfg["model"]
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.history = []

    def _headers(self):
        if self.provider == "claude":
            return {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        return {
            "Authorization": "Bearer %s" % self.api_key,
            "Content-Type": "application/json",
        }

    def chat(self, message, system=None, history=None):
        """Text chat with LLM."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": message})

        if self.provider == "claude":
            return self._chat_claude(messages)
        return self._chat_openai(messages)

    def _chat_openai(self, messages):
        url = "%s/chat/completions" % self.base_url
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        try:
            r = requests.post(url, headers=self._headers(), json=body, timeout=60)
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            self.history.append({"role": "user", "content": messages[-1]["content"]})
            self.history.append({"role": "assistant", "content": content})
            return content
        except Exception as e:
            return "[LLM Error: %s]" % str(e)

    def _chat_claude(self, messages):
        url = "%s/messages" % self.base_url
        system = messages[0]["content"] if messages[0]["role"] == "system" else None
        body_msgs = [m for m in messages if m["role"] != "system"]
        body = {
            "model": self.model,
            "messages": body_msgs,
            "max_tokens": self.max_tokens,
        }
        if system:
            body["system"] = system
        try:
            r = requests.post(url, headers=self._headers(), json=body, timeout=60)
            r.raise_for_status()
            data = r.json()
            content = data["content"][0]["text"]
            self.history.append({"role": "user", "content": body_msgs[-1]["content"]})
            self.history.append({"role": "assistant", "content": content})
            return content
        except Exception as e:
            return "[LLM Error: %s]" % str(e)

    def vision(self, prompt, bgr_image, system=None):
        """Vision chat with image."""
        import cv2
        _, jpg = cv2.imencode('.jpg', bgr_image)
        b64 = base64.b64encode(jpg.tobytes()).decode()

        if self.provider == "claude":
            return self._vision_claude(prompt, b64, system)
        return self._vision_openai(prompt, b64, system)

    def _vision_openai(self, prompt, b64, system):
        url = "%s/chat/completions" % self.base_url
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64,%s" % b64
                }}
            ]
        })
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        try:
            r = requests.post(url, headers=self._headers(), json=body, timeout=30)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return "[Vision Error: %s]" % str(e)

    def _vision_claude(self, prompt, b64, system):
        url = "%s/messages" % self.base_url
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": b64
                }},
                {"type": "text", "text": prompt}
            ]}]
        }
        if system:
            body["system"] = system
        try:
            r = requests.post(url, headers=self._headers(), json=body, timeout=30)
            r.raise_for_status()
            return r.json()["content"][0]["text"]
        except Exception as e:
            return "[Vision Error: %s]" % str(e)

    def clear_history(self):
        self.history = []
