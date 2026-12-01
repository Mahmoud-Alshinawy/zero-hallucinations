"""Serve the built admission chat. Use --fake to demo it without an API key."""

import argparse
import csv
import json
import logging
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import config

DIST = config.ROOT / "frontend" / "dist"
UNIVERSITIES = config.UNIVERSITIES_FILE
PORT = int(os.environ.get("PORT", "8000"))
SERVER_ERROR = "The chat service couldn’t answer your question."
_lock = threading.Lock()  # The search index and LLM calls are shared across requests.

FAKE_UNKNOWN = "I don't know based on the documents."
FAKE_CHUNKS = {
    "KSU_admission_criteria.txt#3": {
        "url": "https://dar.ksu.edu.sa/sites/dar.ksu.edu.sa/files/2026-06/admgen.pdf",
        "text": "30% high school GPA + 30% General Aptitude Test (Qudurat) + 40% Achievement Test (Tahsili).",
    },
    "IAU_acceptance_procedure.txt#0": {
        "url": "https://admitportal.iau.edu.sa/web/en/Article/Index/38",
        "text": "30% Secondary School GPA + 30% General Aptitude Test + 40% Standard Achievement Admission Test",
    },
    "KAU_admission_guide_1448.txt#4": {
        "url": "https://kau.edu.sa/web/static/0412f4dc-d471-44d8-b954-532a0638fc9a",
        "text": "تحسب درجة اختبار كفايات اللغة الإنجليزية (STEP) ضمن معايير المفاضلة بنسبة 10% من الدرجة الموزونة.",
    },
}
FAKE_STOPS = {
    "fake unknown": ("answer", FAKE_UNKNOWN),
    "fake timeout": ("timeout", "The search took too long to finish."),
    "fake steplimit": ("max_steps", "I couldn’t finish checking the documents for this question."),
}


def _chat_payload(result, chunks, unknown_prefix):
    answer = result["answer"]
    stopped = result["stopped"]
    urls = result["source_urls"]
    return {
        "answer": answer,
        "stopped": stopped,
        "is_unknown": answer.startswith(unknown_prefix) or stopped == "guardrail",
        "history": result["history"],
        "tools_used": result["tools_used"],
        "sources": [
            {
                "id": chunk_id,
                "label": Path(chunk_id.rsplit("#", 1)[0]).stem,
                "url": urls.get(chunk_id),
                "text": chunks.get(chunk_id, {}).get("text", ""),
            }
            for chunk_id in result["sources"]
        ],
    }


def _fake_chat(question, history):
    command = FAKE_STOPS.get(question.casefold())
    stopped = "answer"
    sources = []
    if command:
        stopped, answer = command
    elif re.search(r"[\u0600-\u06ff]", question):
        answer = "في جامعة الملك عبدالعزيز، يُحسب اختبار كفايات اللغة الإنجليزية (STEP) بنسبة 10% من الدرجة الموزونة للمتقدمين الحاصلين على درجته."
        sources = ["KAU_admission_guide_1448.txt#4"]
    else:
        answer = ("For the direct admission programs listed in King Saud University’s guide, the weights are "
                  "30% high school GPA, 30% Qudurat, and 40% Tahsili. Imam Abdulrahman Bin Faisal University "
                  "lists the same weights in its admission procedure.")
        sources = ["KSU_admission_criteria.txt#3", "IAU_acceptance_procedure.txt#0"]

    result = {
        "answer": answer,
        "stopped": stopped,
        "sources": sources,
        "source_urls": {chunk_id: FAKE_CHUNKS[chunk_id]["url"] for chunk_id in sources},
        "tools_used": ["search_docs"] if sources else [],
        "history": history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": json.dumps({"answer": answer}, ensure_ascii=False)},
        ],
    }
    return _chat_payload(result, FAKE_CHUNKS, FAKE_UNKNOWN)


def _real_chat(question, history, university):
    import agent
    import answer
    import rag

    with _lock:
        result = agent.run_agent(question, history=history, university=university)
        chunks = {chunk["id"]: chunk for chunk in rag.get_store()["chunks"]} if result["sources"] else {}
    return _chat_payload(result, chunks, answer.I_DONT_KNOW)


class ChatHandler(BaseHTTPRequestHandler):
    def _send(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/api/universities":
            try:
                prefixes = {
                    entry.name.partition("_")[0]
                    for entry in config.CORPUS_DIR.glob("*_*")
                    if entry.is_file()
                }
                with UNIVERSITIES.open(encoding="utf-8-sig", newline="") as file:
                    rows = [{key: row[key] for key in ("prefix", "name_en", "name_ar")}
                            for row in csv.DictReader(file) if row["prefix"] in prefixes]
            except (OSError, UnicodeError, csv.Error, KeyError):
                logging.exception("Could not load the university list")
                return self._send_json(500, {"error": "The university list is unavailable."})
            self._send_json(200, rows)
        elif path == "/api/health":
            self._send_health()
        else:
            self._send_static(path)

    def _send_health(self):
        if self.server.fake:
            return self._send_json(200, {"ok": True, "chunks": len(FAKE_CHUNKS), "corpus": "fake", "provider": "fake"})
        try:
            import rag

            with _lock:
                chunks = len(rag.get_store()["chunks"])
            payload = {"ok": True, "chunks": chunks, "corpus": config.CORPUS_DIR.name, "provider": config.LLM_PROVIDER}
        except Exception:
            logging.exception("Chat health check failed")
            return self._send_json(500, {"error": SERVER_ERROR})
        self._send_json(200, payload)

    def _send_static(self, path):
        file = (DIST / (path.lstrip("/") or "index.html")).resolve()
        if not file.is_relative_to(DIST.resolve()) or not file.is_file():
            file = DIST / "index.html"
        if not file.is_file():
            return self._send(500, b"React app not built: run npm install and npm run build in frontend/.",
                              "text/plain; charset=utf-8")
        self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")

    def do_POST(self):
        if self.path.partition("?")[0] != "/api/chat":
            return self._send_json(404, {"error": "That chat endpoint is unavailable."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 0:
                raise ValueError("invalid content length")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            question = body.get("question", "")
            history = body.get("history", [])
            university = body.get("university", "")
            if not isinstance(question, str) or not isinstance(university, str):
                raise ValueError("expected text")
            if history is None:
                history = []
            if not isinstance(history, list):
                raise ValueError("expected a list")
            question = question.strip()
            university = university.strip() or None
        except (ValueError, TypeError):
            return self._send_json(400, {"error": "The chat request was invalid."})
        if not question:
            return self._send_json(400, {"error": "Enter a question to start the search."})

        try:
            if self.server.fake:
                payload = _fake_chat(question, history)
            else:
                payload = _real_chat(question, history, university)
        except Exception:
            logging.exception("Chat request failed")
            return self._send_json(500, {"error": SERVER_ERROR})
        self._send_json(200, payload)

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true", help="serve sample answers without calling the agent")
    args = parser.parse_args()
    if not args.fake:
        print("Warming up the admission search index …", flush=True)
        import agent  # Load the live agent and its dependencies before reporting readiness.
        import rag

        rag.get_store()

    with ThreadingHTTPServer(("127.0.0.1", PORT), ChatHandler) as server:
        server.fake = args.fake
        mode = " (fake mode)" if args.fake else ""
        print(f"Zero Hallucinations chat ready{mode}: http://localhost:{server.server_port}  (Ctrl+C to stop)", flush=True)
        server.serve_forever()
