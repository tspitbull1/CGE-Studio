import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from app.arena_backends import ModelProfile, check_backend, generate

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args): pass
    def do_GET(self):
        if self.path == "/api/tags": body = {"models":[{"name":"qwen-test:latest"}]}
        elif self.path == "/v1/models": body = {"data":[{"id":"qwen-test"}]}
        else: self.send_error(404); return
        raw=json.dumps(body).encode(); self.send_response(200)
        self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        n=int(self.headers.get("Content-Length","0")); json.loads(self.rfile.read(n))
        if self.path == "/api/chat": body={"message":{"content":"Ollama test answer"},"prompt_eval_count":12,"eval_count":7}
        elif self.path == "/v1/chat/completions": body={"choices":[{"message":{"content":"llama.cpp test answer"}}],"usage":{"prompt_tokens":10,"completion_tokens":6}}
        else: self.send_error(404); return
        raw=json.dumps(body).encode(); self.send_response(200)
        self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(raw)))
        self.end_headers(); self.wfile.write(raw)

def make_server(handler=Handler):
    server=ThreadingHTTPServer(("127.0.0.1",0),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server

def test_ollama_health_and_generation():
    s=make_server()
    try:
        p=ModelProfile("test","ollama",f"http://127.0.0.1:{s.server_port}","qwen-test:latest")
        assert check_backend(p)["model_found"] is True
        r=generate(p,"hello",seed=17)
        assert r.status=="SUCCESS" and r.text=="Ollama test answer"
        assert r.completion_tokens==7
    finally: s.shutdown(); s.server_close()

def test_openai_compatible_generation():
    s=make_server()
    try:
        p=ModelProfile("test","openai",f"http://127.0.0.1:{s.server_port}/v1","qwen-test")
        assert check_backend(p)["ok"] is True
        r=generate(p,"hello",temperature=0.2)
        assert r.status=="SUCCESS" and r.text=="llama.cpp test answer"
        assert r.tokens_per_second is not None
    finally: s.shutdown(); s.server_close()

def test_empty_prompt_rejected():
    p=ModelProfile("test","ollama","http://127.0.0.1:11434","qwen")
    try: generate(p,"   ")
    except ValueError: pass
    else: raise AssertionError("empty prompt should be rejected")

def test_invalid_backend_rejected():
    p=ModelProfile("test","transformers-magic","http://localhost","model")
    try: p.validate()
    except ValueError: pass
    else: raise AssertionError("unsupported backend should be rejected")

def test_backend_timeout_is_not_reported_as_success():
    class SlowHandler(Handler):
        def do_POST(self):
            time.sleep(1.2)
            super().do_POST()
    s=make_server(SlowHandler)
    try:
        p=ModelProfile("slow","ollama",f"http://127.0.0.1:{s.server_port}","qwen-test:latest",timeout=1)
        result=generate(p,"hello")
        assert result.status=="TIMEOUT" and result.text==""
    finally: s.shutdown(); s.server_close()
