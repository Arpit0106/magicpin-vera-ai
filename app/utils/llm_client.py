import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional


class LLMClient:
    """Multi-provider, deterministic, budget-aware LLM client.

    Reads credentials strictly from environment variables (never hardcoded).
    Respects caller-supplied timeouts so endpoints never violate the 30s judge budget.
    """

    def _config(self) -> Dict[str, str]:
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        api_key = os.environ.get("LLM_API_KEY", "").strip()

        if not provider:
            if os.environ.get("OPENAI_API_KEY"):
                provider = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.environ.get("GEMINI_API_KEY"):
                provider = "gemini"
            elif os.environ.get("DEEPSEEK_API_KEY"):
                provider = "deepseek"
            elif os.environ.get("GROQ_API_KEY"):
                provider = "groq"
            else:
                provider = "deterministic"

        if not api_key:
            key_map = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
                "groq": "GROQ_API_KEY",
            }
            env_name = key_map.get(provider)
            if env_name:
                api_key = os.environ.get(env_name, "").strip()

        default_models = {
            "openai": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            "anthropic": "claude-3-5-sonnet-20241022",
            "gemini": "gemini-1.5-flash",
            "deepseek": "deepseek-chat",
            "groq": "llama-3.1-70b-versatile",
            "ollama": os.environ.get("OLLAMA_MODEL", "llama3"),
            "deterministic": "deterministic-grounded-v2",
        }
        model = os.environ.get("LLM_MODEL", "").strip() or default_models.get(provider, "deterministic-grounded-v2")
        ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        if ollama_url.endswith("/api/chat"):
            ollama_url = ollama_url[: -len("/api/chat")]
        return {
            "provider": provider,
            "api_key": api_key,
            "model": model,
            "ollama_url": ollama_url,
            "ollama_fallback": os.environ.get("OLLAMA_FALLBACK", "false").lower() == "true",
        }

    def active_model_name(self) -> str:
        cfg = self._config()
        if cfg["provider"] == "deterministic" or (cfg["provider"] not in ("ollama", "deterministic") and not cfg["api_key"]):
            return "hybrid-deterministic-v2"
        return f"{cfg['provider']}:{cfg['model']}"

    def is_llm_enabled(self) -> bool:
        cfg = self._config()
        if cfg["provider"] == "deterministic":
            return False
        if cfg["provider"] == "ollama":
            return True
        return bool(cfg["api_key"])

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 600,
        timeout: float = 8.0,
        json_mode: bool = True,
    ) -> Optional[str]:
        """Execute a chat completion within a strict timeout budget.

        Returns None on missing credentials, network error, rate limit, or timeout
        so the caller immediately falls back to deterministic grounded composition.
        """
        cfg = self._config()
        provider = cfg["provider"]
        if provider == "deterministic" or timeout <= 0.5:
            return None

        start = time.monotonic()

        try:
            if provider == "openai" and cfg["api_key"]:
                return self._call_openai_compat(
                    url="https://api.openai.com/v1/chat/completions",
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                    supports_seed=True,
                )
            if provider == "deepseek" and cfg["api_key"]:
                return self._call_openai_compat(
                    url="https://api.deepseek.com/v1/chat/completions",
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                    supports_seed=False,
                )
            if provider == "groq" and cfg["api_key"]:
                return self._call_openai_compat(
                    url="https://api.groq.com/openai/v1/chat/completions",
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                    supports_seed=False,
                )
            if provider == "anthropic" and cfg["api_key"]:
                return self._call_anthropic(
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            if provider == "gemini" and cfg["api_key"]:
                return self._call_gemini(
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                )
            if provider == "ollama":
                return self._call_ollama(
                    base_url=cfg["ollama_url"],
                    model=cfg["model"],
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                )
        except Exception:
            pass

        # Optional local Ollama fallback only when explicitly enabled and time remains.
        remaining = timeout - (time.monotonic() - start)
        if cfg["ollama_fallback"] and provider != "ollama" and remaining >= 3.0:
            try:
                return self._call_ollama(
                    base_url=cfg["ollama_url"],
                    model=os.environ.get("OLLAMA_MODEL", "llama3"),
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=remaining,
                    json_mode=json_mode,
                )
            except Exception:
                return None

        return None

    def _call_openai_compat(
        self,
        url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
        json_mode: bool,
        supports_seed: bool,
    ) -> Optional[str]:
        payload: Dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if supports_seed:
            payload["seed"] = 42

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

    def _call_anthropic(
        self,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
    ) -> Optional[str]:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        chat_msgs = [m for m in messages if m["role"] != "system"]
        payload: Dict[str, object] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": chat_msgs,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["content"][0]["text"]

    def _call_gemini(
        self,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
        json_mode: bool,
    ) -> Optional[str]:
        text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        gen_cfg: Dict[str, object] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": gen_cfg,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_ollama(
        self,
        base_url: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
        json_mode: bool,
    ) -> Optional[str]:
        payload: Dict[str, object] = {
            "model": model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": 42,
            },
        }
        if json_mode:
            payload["format"] = "json"

        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["message"]["content"]


llm_client = LLMClient()
