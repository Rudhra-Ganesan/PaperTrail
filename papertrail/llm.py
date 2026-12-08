"""Thin provider-agnostic LLM wrapper that records tokens, latency and cost per call."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from . import config


@dataclass
class Call:
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float

    @property
    def cost(self) -> float:
        return config.cost_usd(self.model, self.input_tokens, self.output_tokens)


@dataclass
class Usage:
    calls: list[Call] = field(default_factory=list)

    def add(self, c: Call):
        self.calls.append(c)

    def summary(self) -> dict:
        return {
            "llm_calls": len(self.calls),
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "llm_seconds": round(sum(c.seconds for c in self.calls), 2),
            "cost_usd": round(sum(c.cost for c in self.calls), 6),
        }


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or config.PROVIDER).lower()
        self.model = model or config.default_model(self.provider)
        if self.provider == "gemini":
            from google import genai

            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set. Put it in PaperTrail/.env")
            self.client = genai.Client(api_key=key)
        else:
            from openai import OpenAI

            if self.provider == "groq":
                key = os.getenv("GROQ_API_KEY")
                if not key:
                    raise RuntimeError("GROQ_API_KEY is not set. Put it in PaperTrail/.env")
                self.client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)
            elif self.provider == "ollama":
                self.client = OpenAI(
                    base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"), api_key="ollama"
                )
            else:
                raise ValueError(f"Unknown provider {self.provider}")

    def complete(self, system: str, user: str, usage: Usage | None = None, json_mode: bool = True) -> str:
        delay = 5.0
        for attempt in range(8):
            t0 = time.perf_counter()
            try:
                text, tin, tout = self._call(system, user, json_mode)
            except Exception as e:  # rate limits / transient errors
                msg = str(e).lower()
                transient = any(s in msg for s in ("429", "rate", "quota", "503", "500", "unavailable", "overloaded", "timeout", "resource_exhausted"))
                if not transient or attempt == 7:
                    raise
                wait = _retry_after(msg) or delay
                time.sleep(wait)
                delay = min(delay * 2, 90)
                continue
            if usage is not None:
                usage.add(Call(self.model, tin, tout, time.perf_counter() - t0))
            return text
        raise RuntimeError("unreachable")

    def _call(self, system: str, user: str, json_mode: bool):
        if self.provider == "gemini":
            from google.genai import types

            cfg = types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                response_mime_type="application/json" if json_mode else "text/plain",
            )
            r = self.client.models.generate_content(model=self.model, contents=user, config=cfg)
            um = r.usage_metadata
            tin = getattr(um, "prompt_token_count", 0) or 0
            tout = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
            return r.text or "", tin, tout
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        u = r.usage
        return r.choices[0].message.content or "", (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)


def _retry_after(msg: str) -> float | None:
    m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retrydelay['\": ]+(\d+)s", msg)
    return float(m.group(1)) + 1 if m else None


def parse_json(text: str) -> dict:
    """Parse model JSON; a bare list (models sometimes skip the wrapper object) becomes {"claims": [...]}."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise
        data = json.loads(m.group(0))
    return {"claims": data} if isinstance(data, list) else data
