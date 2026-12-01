import { useEffect, useRef, useState } from "react";

const TITLE = "Zero Hallucinations: Saudi university admission assistant";
const SUGGESTIONS = [
  "How does King Saud University calculate the weighted score for direct admission?",
  "هل تُحتسب درجة اختبار STEP في النسبة الموزونة لجامعة الملك عبدالعزيز؟",
  "Do King Saud University and Imam Abdulrahman Bin Faisal University use the same admission score weights?",
];
const RETRYABLE_STOPS = new Set(["timeout", "llm_error", "max_steps"]);
const CHAT_ERROR = "The chat service couldn’t answer your question.";
const STORAGE_KEY = "admission-chat";
const PERCENTAGE = /([0-9٠-٩۰-۹]+(?:[.,٫][0-9٠-٩۰-۹]+)?[ \u00a0]*[%٪])/g;

function restoreConversation() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY));
    if (Array.isArray(saved?.turns) && Array.isArray(saved?.history)) return saved;
  } catch {
    // The chat can still run if tab storage is unavailable.
  }
  return { turns: [], history: [] };
}

export default function App() {
  const [conversation, setConversation] = useState(restoreConversation);
  const [pending, setPending] = useState(null);
  const activeRequest = useRef(false);
  const [input, setInput] = useState("");
  const [university, setUniversity] = useState("");
  const [universities, setUniversities] = useState([]);
  const [listFailed, setListFailed] = useState(false);
  const [listAttempt, setListAttempt] = useState(0);
  const endRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(conversation));
    } catch {
      // Keep the conversation in memory if tab storage fills up.
    }
  }, [conversation]);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/universities", {
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)]),
    })
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then(setUniversities)
      .catch(() => {
        if (!controller.signal.aborted) setListFailed(true);
      });
    return () => controller.abort();
  }, [listAttempt]);

  useEffect(() => {
    if (pending || conversation.turns.length) endRef.current?.scrollIntoView({ block: "end" });
  }, [conversation, pending]);

  async function ask(question, selectedUniversity = university, retryId) {
    question = question.trim();
    if (!question || activeRequest.current) return;
    activeRequest.current = true;

    // Replace the latest failed reply in place. An older retry becomes a new turn.
    const retryLatest = retryId && retryId === conversation.turns.at(-1)?.id;
    const turn = { id: retryLatest ? retryId : crypto.randomUUID(), question, university: selectedUniversity };
    const previousTurns = retryLatest ? conversation.turns.slice(0, -1) : conversation.turns;
    if (!retryId) setInput("");
    setPending(turn);
    let reply;
    let history = conversation.history;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, university: selectedUniversity, history }),
        signal: AbortSignal.timeout(200_000),
      });
      if (!response.ok) {
        reply = { error: CHAT_ERROR };
      } else {
        const { answer, sources, stopped, is_unknown, history: nextHistory } = await response.json();
        if (typeof answer !== "string" || !Array.isArray(sources) || !Array.isArray(nextHistory)) {
          reply = { error: CHAT_ERROR };
        } else {
          reply = { answer, sources, stopped, is_unknown };
          if (!RETRYABLE_STOPS.has(stopped)) history = nextHistory;
        }
      }
    } catch (error) {
      reply = {
        error: error.name === "TimeoutError"
          ? "The chat service took too long to respond."
          : "I couldn’t reach the chat service.",
      };
    } finally {
      setConversation({ turns: [...previousTurns, { ...turn, reply }], history });
      setPending(null);
      activeRequest.current = false;
      inputRef.current?.focus({ preventScroll: true });
    }
  }

  const turns = !pending
    ? conversation.turns
    : conversation.turns.at(-1)?.id === pending.id
      ? [...conversation.turns.slice(0, -1), pending]
      : [...conversation.turns, pending];

  return (
    <div className="app">
      <header className="page-header">
        <div className="content">
          <h1>{TITLE}</h1>
          <p>Ask in English or Arabic and see which official admission documents support the answer.</p>
        </div>
      </header>

      <main className="chat">
        {turns.length === 0 ? (
          <section className="content suggestions" aria-label="Example questions">
            <h2>Try an example</h2>
            {SUGGESTIONS.map((question) => (
              <button key={question} type="button" dir="auto" onClick={() => ask(question)}>
                {question}
              </button>
            ))}
          </section>
        ) : (
          <div className="content conversation" role="log" aria-label="Conversation">
            {turns.map((turn) => (
              <div className="turn" key={turn.id}>
                <div className="msg user" aria-label="Your question">
                  <MessageText text={turn.question} />
                </div>
                {turn.reply ? (
                  <Reply
                    reply={turn.reply}
                    busy={Boolean(pending)}
                    onRetry={() => ask(turn.question, turn.university, turn.id)}
                  />
                ) : (
                  <div className="msg bot loading" role="status">Searching the official documents…</div>
                )}
              </div>
            ))}
            <div ref={endRef} />
          </div>
        )}
      </main>

      <div className="composer-area">
        <form
          className="content composer"
          onSubmit={(event) => { event.preventDefault(); ask(input); }}
        >
          <div className="university-field">
            <label htmlFor="university">University</label>
            <select id="university" value={university} onChange={(event) => setUniversity(event.target.value)}>
              <option value="">All universities</option>
              {universities.map(({ prefix, name_en, name_ar }) => (
                <option value={prefix} key={prefix}>{name_en} — {name_ar}</option>
              ))}
            </select>
          </div>
          {listFailed && (
            <div className="list-error">
              <span role="status">The university list is unavailable.</span>
              <button type="button" className="retry" onClick={() => {
                setListFailed(false);
                setListAttempt((attempt) => attempt + 1);
              }}>Try again</button>
            </div>
          )}
          <div className="question-field">
            <label className="sr-only" htmlFor="question">Admission question</label>
            <input
              id="question"
              ref={inputRef}
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask about admission…"
              dir="auto"
            />
            <button className="send" type="submit" disabled={Boolean(pending) || !input.trim()}>Send</button>
          </div>
        </form>
      </div>
    </div>
  );
}

function MessageText({ text }) {
  return (
    <div className="message-text" dir="auto">
      {text.split(PERCENTAGE).map((part, index) => (
        index % 2 ? <bdi dir="ltr" key={index}>{part}</bdi> : part
      ))}
    </div>
  );
}

function Reply({ reply, busy, onRetry }) {
  const warning = RETRYABLE_STOPS.has(reply.stopped);
  const appearance = reply.error ? "error" : warning ? "warning" : reply.is_unknown ? "unknown" : "";
  return (
    <div className={"msg bot " + appearance} aria-label="Assistant reply">
      {reply.is_unknown && <p className="reply-label">Not in the official documents</p>}
      <MessageText text={reply.error || reply.answer} />
      {(reply.error || warning) && (
        <button className="retry" type="button" disabled={busy} onClick={onRetry}>Try again</button>
      )}
      {reply.sources?.length > 0 && (
        <ul className="sources" aria-label="Official sources">
          {reply.sources.map((source) => {
            const label = source.id.replace(/#(\d+)$/, " #$1");
            return (
              <li key={source.id}>
                {source.url ? (
                  <a className="chip" href={source.url} target="_blank" rel="noopener noreferrer" title={source.label}>
                    <bdi>{label}</bdi><span aria-hidden="true">↗</span><span className="sr-only"> (opens in a new tab)</span>
                  </a>
                ) : (
                  <span className="chip" title={source.label}><bdi>{label}</bdi></span>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
