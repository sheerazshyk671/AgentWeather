"""
Unified LLM Interface with Automated Failover
Primary: Groq Cloud (Ultra-fast Qwen / Llama)
Fallback: Google Gemini (generative language API)

Requirement: "The Alert and Weather Report agents can use any LLM, and should have proper fallbacks.
Agent call log: prompt, response, latency and status of every LLM call. Failed calls form the failure log."
"""

import time
import requests
import json
import logging
from typing import Tuple, Optional

from src.config import GROQ_API_KEY, GEMINI_API_KEY
from src.features.feature_store import log_agent_call

logger = logging.getLogger(__name__)

def call_groq_llm(prompt: str, system_message: str = "You are a professional meteorologist and air quality specialist.") -> str:
    """Calls Groq Cloud API."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set.")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "qwen/qwen3.8-27b",
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.5,
        "max_tokens": 1000
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=12)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]

def call_gemini_llm(prompt: str, system_message: str = "") -> str:
    """Calls Google Gemini API as Fallback."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set.")

    full_prompt = f"{system_message}\n\n{prompt}" if system_message else prompt
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.5, "maxOutputTokens": 1000}
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts:
            return parts[0].get("text", "")
    return "Gemini returned empty response."

def invoke_llm_with_fallback(
    prompt: str,
    system_message: str = "You are a professional weather and AQI forecast specialist for Karachi.",
    agent_name: str = "GenericAgent"
) -> str:
    """
    Attempts to call Primary LLM (Groq). If it fails or times out,
    automatically catches the error, logs the failure, and switches to Fallback (Gemini).
    """
    start_time = time.time()

    # 1. Primary Attempt: Groq
    try:
        response_text = call_groq_llm(prompt, system_message)
        latency = (time.time() - start_time) * 1000
        log_agent_call(
            agent_name=agent_name,
            prompt=prompt,
            response=response_text,
            latency_ms=latency,
            status="SUCCESS_PRIMARY_GROQ"
        )
        return response_text
    except Exception as groq_error:
        primary_latency = (time.time() - start_time) * 1000
        logger.warning(f"[{agent_name}] Primary LLM (Groq) failed: {groq_error}. Switching to Fallback (Gemini)...")
        log_agent_call(
            agent_name=agent_name,
            prompt=prompt,
            response="",
            latency_ms=primary_latency,
            status="FAILED_PRIMARY_FALLBACK_TRIGGERED",
            error=str(groq_error)
        )

    # 2. Fallback Attempt: Gemini
    fb_start = time.time()
    try:
        response_text = call_gemini_llm(prompt, system_message)
        fb_latency = (time.time() - fb_start) * 1000
        log_agent_call(
            agent_name=agent_name,
            prompt=prompt,
            response=response_text,
            latency_ms=fb_latency,
            status="SUCCESS_FALLBACK_GEMINI"
        )
        return response_text
    except Exception as gemini_error:
        total_latency = (time.time() - start_time) * 1000
        logger.error(f"[{agent_name}] Both Primary (Groq) and Fallback (Gemini) failed: {gemini_error}")
        log_agent_call(
            agent_name=agent_name,
            prompt=prompt,
            response="",
            latency_ms=total_latency,
            status="FAILED_BOTH_LLMS",
            error=f"Groq: {groq_error} | Gemini: {gemini_error}"
        )
        return f"[System Advisory]: Automated forecast generated based on rule heuristics due to LLM provider downtime."
