"""Ultra-Lean Multi-Backend LLM Router: Gemini Flash -> OpenAI-Compat -> Local Ollama -> Free Zero-Key Cloud LLM -> Seed Bank."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from .config import SETTINGS
from .db import get_runtime_setting, log_cost

# Approximate pricing per 1M tokens (USD) for transparent budget tracking
GEMINI_FLASH_IN_PER_M = 0.15
GEMINI_FLASH_OUT_PER_M = 0.60
POLLINATIONS_OPENAI_URL = "https://text.pollinations.ai/openai"
_LAST_FREE_LLM_TS = 0.0


def _extract_json_block(text: str) -> Optional[Any]:
    """Robustly parse JSON even if wrapped in markdown code fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try finding outermost {...} or [...]
        for opener, closer in [("{", "}"), ("[", "]")]:
            start = cleaned.find(opener)
            end = cleaned.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


class LLMRouter:
    """Zero-waste LLM router supporting $0 local Ollama and pennies-per-day Gemini Flash."""

    def get_effective_config(self) -> Dict[str, str]:
        return {
            "llm_mode": get_runtime_setting("llm_mode", SETTINGS.llm_mode) or "auto",
            "gemini_api_key": get_runtime_setting("gemini_api_key", SETTINGS.gemini_api_key) or "",
            "gemini_model": get_runtime_setting("gemini_model", SETTINGS.gemini_model) or "gemini-2.5-flash",
            "ollama_base_url": get_runtime_setting("ollama_base_url", SETTINGS.ollama_base_url) or "http://localhost:11434",
            "ollama_model": get_runtime_setting("ollama_model", SETTINGS.ollama_model) or "llama3.1:8b",
            "openai_compat_base_url": get_runtime_setting("openai_compat_base_url", SETTINGS.openai_compat_base_url) or "",
            "openai_compat_api_key": get_runtime_setting("openai_compat_api_key", SETTINGS.openai_compat_api_key) or "",
            "openai_compat_model": get_runtime_setting("openai_compat_model", SETTINGS.openai_compat_model) or "",
        }

    def probe_backends(self) -> Dict[str, Any]:
        cfg = self.get_effective_config()
        ollama_ok = False
        ollama_models = []
        try:
            r = httpx.get(f"{cfg['ollama_base_url'].rstrip('/')}/api/tags", timeout=1.5)
            if r.status_code == 200:
                ollama_ok = True
                ollama_models = [m.get("name", "") for m in r.json().get("models", [])]
        except Exception:
            pass

        return {
            "mode": cfg["llm_mode"],
            "gemini_configured": bool(cfg["gemini_api_key"]),
            "gemini_model": cfg["gemini_model"],
            "ollama_running": ollama_ok,
            "ollama_model": cfg["ollama_model"],
            "ollama_models": ollama_models,
            "openai_compat_configured": bool(cfg["openai_compat_base_url"] and cfg["openai_compat_api_key"]),
            "free_cloud_llm_ready": True,
            "local_seed_ready": True,
        }

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        operation: str = "generate",
        temperature: float = 0.95,
    ) -> Tuple[Optional[Any], str]:
        """Try configured backends in ultra-lean priority order. Returns (parsed_json_or_None, backend_name)."""
        cfg = self.get_effective_config()
        mode = cfg["llm_mode"].lower()

        order = []
        if mode == "gemini":
            order = ["gemini"]
        elif mode == "ollama":
            order = ["ollama"]
        elif mode == "openai_compat":
            order = ["openai_compat"]
        elif mode == "pollinations_free":
            order = ["pollinations_free"]
        elif mode == "local_seed":
            return None, "local_seed"
        else:
            # 'auto' mode: Gemini (if key set) -> OpenAI-compat -> local Ollama ($0) -> Free Cloud LLM ($0) -> local_seed
            if cfg["gemini_api_key"]:
                order.append("gemini")
            if cfg["openai_compat_base_url"] and cfg["openai_compat_api_key"]:
                order.append("openai_compat")
            order.append("ollama")
            order.append("pollinations_free")

        for backend in order:
            try:
                if backend == "gemini" and cfg["gemini_api_key"]:
                    res = self._call_gemini(cfg, system_prompt, user_prompt, operation, temperature)
                    if res is not None:
                        return res, f"gemini:{cfg['gemini_model']}"
                elif backend == "ollama":
                    res = self._call_ollama(cfg, system_prompt, user_prompt, operation, temperature)
                    if res is not None:
                        return res, f"ollama:{cfg['ollama_model']}"
                elif backend == "openai_compat":
                    res = self._call_openai_compat(cfg, system_prompt, user_prompt, operation, temperature)
                    if res is not None:
                        return res, f"openai_compat:{cfg['openai_compat_model']}"
                elif backend == "pollinations_free":
                    res, model_used = self._call_pollinations_free(system_prompt, user_prompt, operation, temperature)
                    if res is not None:
                        return res, f"free_llm:{model_used}"
            except Exception:
                continue

        return None, "local_seed"

    def _call_gemini(
        self,
        cfg: Dict[str, str],
        system_prompt: str,
        user_prompt: str,
        operation: str,
        temperature: float,
    ) -> Optional[Any]:
        model = cfg["gemini_model"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg['gemini_api_key']}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        r = httpx.post(url, json=payload, timeout=45.0)
        r.raise_for_status()
        data = r.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", len(system_prompt + user_prompt) // 4))
        out_tok = int(usage.get("candidatesTokenCount", len(text) // 4))
        usd = (in_tok / 1_000_000) * GEMINI_FLASH_IN_PER_M + (out_tok / 1_000_000) * GEMINI_FLASH_OUT_PER_M
        log_cost("gemini", model, operation, in_tok, out_tok, usd)
        return _extract_json_block(text)

    def _call_ollama(
        self,
        cfg: Dict[str, str],
        system_prompt: str,
        user_prompt: str,
        operation: str,
        temperature: float,
    ) -> Optional[Any]:
        base = cfg["ollama_base_url"].rstrip("/")
        model = cfg["ollama_model"]
        # Quick reachability check so we never stall if Ollama isn't running
        tags = httpx.get(f"{base}/api/tags", timeout=1.5)
        if tags.status_code != 200:
            return None
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": temperature},
        }
        r = httpx.post(f"{base}/api/chat", json=payload, timeout=90.0)
        r.raise_for_status()
        data = r.json()
        text = data.get("message", {}).get("content", "")
        in_tok = int(data.get("prompt_eval_count", len(system_prompt + user_prompt) // 4))
        out_tok = int(data.get("eval_count", len(text) // 4))
        log_cost("ollama", model, operation, in_tok, out_tok, 0.0)
        return _extract_json_block(text)

    def _call_openai_compat(
        self,
        cfg: Dict[str, str],
        system_prompt: str,
        user_prompt: str,
        operation: str,
        temperature: float,
    ) -> Optional[Any]:
        base = cfg["openai_compat_base_url"].rstrip("/")
        model = cfg["openai_compat_model"]
        headers = {
            "Authorization": f"Bearer {cfg['openai_compat_api_key']}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        r = httpx.post(f"{base}/chat/completions", headers=headers, json=payload, timeout=45.0)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        # Ultra-lean providers like Groq/DeepSeek/OpenRouter average ~$0.10/M
        usd = ((in_tok + out_tok) / 1_000_000) * 0.15
        log_cost("openai_compat", model, operation, in_tok, out_tok, usd)
        return _extract_json_block(text)

    def _call_pollinations_free(
        self,
        system_prompt: str,
        user_prompt: str,
        operation: str,
        temperature: float,
    ) -> Tuple[Optional[Any], str]:
        """Zero-cost ($0.00), zero-API-key cloud OpenAI-compatible JSON writers' room with smart 45s rate-limit awareness."""
        global _LAST_FREE_LLM_TS
        # Pollinations Classic free tier allows 1 reply per ~45s per IP; avoid pointless 402 spam!
        now = time.time()
        if _LAST_FREE_LLM_TS > 0 and (now - _LAST_FREE_LLM_TS) < 46.0:
            # Only wait if we're close (<12s left); otherwise return cleanly so 1-call bundle or seed vault runs instantly
            wait_needed = 46.0 - (now - _LAST_FREE_LLM_TS)
            if wait_needed <= 12.0:
                time.sleep(wait_needed)
            else:
                return None, "free_rate_limited"

        for attempt in range(2):
            payload: Dict[str, Any] = {
                "model": "openai-fast",
                "seed": random.randint(1, 999999),
                "temperature": min(1.0, max(0.2, temperature)),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if attempt == 0:
                payload["response_format"] = {"type": "json_object"}
            try:
                r = httpx.post(POLLINATIONS_OPENAI_URL, json=payload, timeout=75.0, follow_redirects=True)
                _LAST_FREE_LLM_TS = time.time()
                if r.status_code in {400, 402}:
                    return None, "free_unavailable"
                if r.status_code in {429, 502, 503, 504}:
                    if attempt == 0:
                        time.sleep(3.0)
                        continue
                    return None, "free_unavailable"
                r.raise_for_status()
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                model_used = str(data.get("model") or "openai-free")
                parsed = _extract_json_block(text)
                if parsed is not None:
                    in_tok = len(system_prompt + user_prompt) // 4
                    out_tok = len(text) // 4
                    log_cost("free_cloud_llm", model_used, operation, in_tok, out_tok, 0.0)
                    return parsed, model_used
            except Exception:
                _LAST_FREE_LLM_TS = time.time()
                if attempt == 0:
                    time.sleep(4.0)
                    continue
        return None, "free_unavailable"


ROUTER = LLMRouter()
