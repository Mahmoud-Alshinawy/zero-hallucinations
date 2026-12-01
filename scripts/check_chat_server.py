"""Smoke-test the chat HTTP API without real model dependencies or an API key."""

import csv
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
READY = re.compile(r"chat ready \(fake mode\): http://localhost:(\d+)")


@contextmanager
def fake_server(corpus):
    env = {**os.environ, "PORT": "0", "CORPUS_DIR": str(corpus)}
    with subprocess.Popen(
        [sys.executable, "-B", "-S", "chat_server.py", "--fake"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as server:
        ready = queue.Queue()

        def read_startup():
            for line in server.stdout:
                match = READY.search(line)
                if match:
                    ready.put(int(match[1]))
                    return
            ready.put(None)

        threading.Thread(target=read_startup, daemon=True).start()
        try:
            try:
                port = ready.get(timeout=15)
            except queue.Empty as error:
                raise RuntimeError("The fake server did not report readiness in 15 seconds.") from error
            assert port, "The fake server did not report a usable port."
            yield f"http://127.0.0.1:{port}"
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def request_json(base, path, *, data=None, status=200):
    request = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        assert response.status == status, f"{path}: expected HTTP {status}, got {response.status}."
        assert response.headers.get_content_type() == "application/json", f"{path} did not return JSON."
        return json.load(response)


def readable_sentence(text):
    assert isinstance(text, str), "Expected a written message."
    assert re.fullmatch(r"\S.*[.!?؟]", text) and len(text.split()) >= 3, "Expected a readable sentence."
    assert not re.search(r"traceback|exception|stack trace", text, re.IGNORECASE), "The message exposed error details."


def check_chat(base, question, *, history=(), university="", stopped="answer", unknown=False, cited=False):
    payload = {"question": question, "history": list(history), "university": university}
    result = request_json(base, "/api/chat", data=json.dumps(payload).encode("utf-8"))
    assert {"answer", "stopped", "is_unknown", "sources", "history"} <= result.keys(), f"{question}: missing reply fields."
    readable_sentence(result["answer"])
    assert result["stopped"] == stopped, f"{question}: incorrect stopped value."
    assert result["is_unknown"] is unknown, f"{question}: incorrect unknown flag."
    returned_history = result["history"]
    assert isinstance(returned_history, list) and len(returned_history) == len(history) + 2, f"{question}: invalid history length."
    assert returned_history[:-2] == list(history), f"{question}: history was lost."
    assert returned_history[-2] == {"role": "user", "content": question}, f"{question}: new question is missing from history."
    assert returned_history[-1]["role"] == "assistant", f"{question}: new answer is missing from history."

    sources = result["sources"]
    assert isinstance(sources, list) and bool(sources) is cited, f"{question}: unexpected citation count."
    for source in sources:
        assert {"id", "label", "url", "text"} <= source.keys(), f"{question}: missing citation fields."
        assert re.fullmatch(r".+#\d+", source["id"]), f"{question}: invalid citation ID."
        assert source["label"] == Path(source["id"].rsplit("#", 1)[0]).stem, f"{question}: invalid citation label."
        assert source["url"].startswith("https://") and source["text"].strip(), f"{question}: citation URL or text is missing."
    return result


def run_checks(corpus):
    supported = {"KSU", "KAU"}
    for prefix in supported:
        (corpus / f"{prefix}_demo.txt").write_text("Demo document.", encoding="utf-8")
    (corpus / "SU_directory.txt").mkdir()
    (corpus / "TAIBAH-demo.txt").touch()
    (corpus / "GENERAL_demo.txt").touch()

    with (ROOT / "data" / "universities.csv").open(encoding="utf-8-sig", newline="") as file:
        universities = [
            {field: row[field] for field in ("prefix", "name_en", "name_ar")}
            for row in csv.DictReader(file) if row["prefix"] in supported
        ]

    with fake_server(corpus) as base:
        health = request_json(base, "/api/health")
        assert health["ok"] is True and health["provider"] == "fake", "Fake health check failed."
        actual = request_json(base, "/api/universities")
        assert {row["prefix"] for row in universities} == supported, "The expected universities are missing from the CSV."
        assert actual == universities, "The university list did not match the CSV rows with clean corpus files."

        normal = check_chat(base, "What are the direct admission weights?", university="KSU", cited=True)
        arabic = check_chat(base, "هل تُحتسب درجة اختبار STEP؟", history=normal["history"], university="KAU", cited=True)
        assert re.search(r"[\u0600-\u06ff]", arabic["answer"]), "The Arabic reply did not contain Arabic."
        unknown = check_chat(base, "fake unknown", unknown=True)
        assert unknown["answer"].startswith("I don't know based on the documents."), "The unknown answer has the wrong prefix."
        check_chat(base, "fake timeout", stopped="timeout")
        check_chat(base, "fake steplimit", stopped="max_steps")
        for data in (b"{broken", b'{"question":"   "}'):
            error = request_json(base, "/api/chat", data=data, status=400)
            readable_sentence(error["error"])


def main():
    try:
        with tempfile.TemporaryDirectory(prefix="chat-corpus-") as folder:
            run_checks(Path(folder))
    except Exception as error:
        print(f"Chat server check failed: {error}", file=sys.stderr)
        return 1
    print("Chat server checks passed: health, corpus-filtered universities, five fake replies, and two HTTP 400 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
