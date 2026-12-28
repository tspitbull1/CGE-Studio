"""Safe adapters for local Ollama and OpenAI-compatible inference servers."""
from __future__ import annotations
import json, socket, time, urllib.error, urllib.request
from dataclasses import asdict, dataclass
from typing import Any

@dataclass(frozen=True)
class ModelProfile:
    name: str
    backend: str
    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 180.0
    def validate(self) -> None:
        if self.backend not in {"openai", "ollama"}: raise ValueError(f"Unsupported backend: {self.backend}")
        if not self.base_url.startswith(("http://", "https://")): raise ValueError("base_url must start with http:// or https://")
        if not self.model.strip(): raise ValueError("model must not be empty")
        if not 1 <= self.timeout <= 3600: raise ValueError("timeout must be between 1 and 3600 seconds")
    def public_dict(self) -> dict[str, Any]:
        data = asdict(self); data.pop("api_key", None); return data

@dataclass
class GenerationResult:
    status: str
    text: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None
    error: str | None = None
    backend: str | None = None
    model: str | None = None
    def to_dict(self) -> dict[str, Any]: return asdict(self)

def _post_json(url: str, payload: dict[str, Any], timeout: float, api_key: str | None = None) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type":"application/json","Accept":"application/json"}
    if api_key: headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response: raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(1200).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)): raise TimeoutError(f"Backend request timed out after {timeout:g}s") from exc
        raise ConnectionError(f"Backend unavailable: {exc.reason}") from exc
    try: result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise RuntimeError("Backend returned invalid JSON") from exc
    if not isinstance(result, dict): raise RuntimeError("Backend response must be a JSON object")
    return result

def check_backend(profile: ModelProfile) -> dict[str, Any]:
    profile.validate()
    if profile.backend == "ollama":
        url = profile.base_url.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, headers={"Accept":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=min(profile.timeout, 10)) as response: data = json.loads(response.read().decode("utf-8"))
        except Exception as exc: return {"ok":False,"error":str(exc),"model_found":False}
        names = [m.get("name","") for m in data.get("models",[])]
        found = profile.model in names or any(n.split(":",1)[0] == profile.model for n in names)
        return {"ok":True,"model_found":found,"available_models":names}
    url = profile.base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Accept":"application/json"})
    if profile.api_key: req.add_header("Authorization", f"Bearer {profile.api_key}")
    try:
        with urllib.request.urlopen(req, timeout=min(profile.timeout,10)) as response: data = json.loads(response.read().decode("utf-8"))
        names = [m.get("id","") for m in data.get("data",[])]
        return {"ok":True,"model_found":(not names or profile.model in names),"available_models":names}
    except Exception as exc: return {"ok":False,"error":str(exc),"model_found":False}

def generate(profile: ModelProfile, prompt: str, *, max_tokens: int = 256, temperature: float = 0.0, seed: int | None = 42, system_prompt: str = "") -> GenerationResult:
    profile.validate()
    if not prompt.strip(): raise ValueError("Prompt must not be empty")
    if not 1 <= max_tokens <= 8192: raise ValueError("max_tokens must be between 1 and 8192")
    if not 0 <= temperature <= 2: raise ValueError("temperature must be between 0 and 2")
    started = time.perf_counter()
    try:
        messages = ([{"role":"system","content":system_prompt}] if system_prompt else []) + [{"role":"user","content":prompt}]
        if profile.backend == "ollama":
            options = {"num_predict":max_tokens,"temperature":temperature}
            if seed is not None: options["seed"] = seed
            data = _post_json(profile.base_url.rstrip("/")+"/api/chat", {"model":profile.model,"messages":messages,"stream":False,"options":options}, profile.timeout)
            text = data.get("message",{}).get("content","")
            prompt_n, completion_n = data.get("prompt_eval_count"), data.get("eval_count")
        else:
            payload = {"model":profile.model,"messages":messages,"max_tokens":max_tokens,"temperature":temperature,"stream":False}
            if seed is not None: payload["seed"] = seed
            data = _post_json(profile.base_url.rstrip("/")+"/chat/completions", payload, profile.timeout, profile.api_key)
            choices = data.get("choices") or []
            text = choices[0].get("message",{}).get("content","") if choices else ""
            usage = data.get("usage") or {}
            prompt_n, completion_n = usage.get("prompt_tokens"), usage.get("completion_tokens")
        elapsed = time.perf_counter()-started
        if not isinstance(text,str) or not text.strip():
            return GenerationResult("GENERATION_FAILED","",elapsed,prompt_n,completion_n,error="Empty model response",backend=profile.backend,model=profile.model)
        tps = completion_n/elapsed if isinstance(completion_n,int) and elapsed>0 else None
        return GenerationResult("SUCCESS",text.strip(),elapsed,prompt_n,completion_n,tps,backend=profile.backend,model=profile.model)
    except TimeoutError as exc:
        return GenerationResult("TIMEOUT","",time.perf_counter()-started,error=str(exc),backend=profile.backend,model=profile.model)
    except Exception as exc:
        return GenerationResult("GENERATION_FAILED","",time.perf_counter()-started,error=str(exc),backend=profile.backend,model=profile.model)
