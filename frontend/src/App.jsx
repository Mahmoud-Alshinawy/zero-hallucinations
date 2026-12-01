import { useEffect, useRef, useState } from "react";

const ALL_UNIVERSITIES = { prefix: "", name_en: "All universities", name_ar: "كل الجامعات" };
const HIDDEN_UNIVERSITIES = new Set(["KKU", "UHB"]);
const RETRYABLE_STOPS = new Set(["timeout", "llm_error", "max_steps"]);
const CHAT_ERROR = "The chat service couldn’t answer your question.";
const STORAGE_KEY = "admission-chat";
const INLINE_REFERENCE = /(\[[^\]\r\n]+\])/g;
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
  const [university, setUniversity] = useState(() => (
    HIDDEN_UNIVERSITIES.has(conversation.university) ? "" : conversation.university || ""
  ));
  const [universities, setUniversities] = useState([]);
  const [listFailed, setListFailed] = useState(false);
  const [generatingTest, setGeneratingTest] = useState(false);
  const [testError, setTestError] = useState("");
  const [listAttempt, setListAttempt] = useState(0);
  const [openSources, setOpenSources] = useState({});
  const chatRef = useRef(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify({ ...conversation, university }));
    } catch {
      // Keep the conversation in memory if tab storage fills up.
    }
  }, [conversation, university]);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/universities", {
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)]),
    })
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then((rows) => {
        const available = rows.filter(({ prefix }) => !HIDDEN_UNIVERSITIES.has(prefix));
        setUniversities(available);
        setUniversity((current) => available.some((row) => row.prefix === current) ? current : "");
      })
      .catch(() => {
        if (!controller.signal.aborted) setListFailed(true);
      });
    return () => controller.abort();
  }, [listAttempt]);

  useEffect(() => {
    const chat = chatRef.current;
    if (chat && (pending || conversation.turns.length)) chat.scrollTop = chat.scrollHeight;
  }, [conversation, pending]);

  async function startTest() {
    if (activeRequest.current) return;
    activeRequest.current = true;
    setGeneratingTest(true);
    setTestError("");
    let question;
    try {
      const previousQuestions = conversation.turns.filter((turn) => turn.generatedTest).map((turn) => turn.question);
      const response = await fetch("/api/hallucination-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ previous_questions: previousQuestions }),
        signal: AbortSignal.timeout(10_000),
      });
      const data = await response.json();
      if (!response.ok || typeof data.question !== "string" || !data.question.trim()) {
        setTestError(data.error || "The chat service couldn’t generate a test question.");
        return;
      }
      question = data.question;
    } catch {
      setTestError("The chat service couldn’t generate a test question.");
      return;
    } finally {
      activeRequest.current = false;
      setGeneratingTest(false);
    }
    await ask(question, { selectedUniversity: "", generatedTest: true });
  }

  async function ask(question, { selectedUniversity = university, retryId, generatedTest = false } = {}) {
    question = question.trim();
    if (!question || activeRequest.current) return;
    activeRequest.current = true;
    setTestError("");

    const retryLatest = retryId && retryId === conversation.turns.at(-1)?.id;
    const turn = {
      id: retryLatest ? retryId : crypto.randomUUID(),
      question,
      university: selectedUniversity,
      generatedTest,
    };
    const previousTurns = retryLatest ? conversation.turns.slice(0, -1) : conversation.turns;
    if (!retryId && !generatedTest) setInput("");
    setPending(turn);
    let reply;
    let history = conversation.history;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          university: selectedUniversity,
          history: generatedTest ? [] : history,
          hallucination_test: generatedTest,
        }),
        signal: AbortSignal.timeout(200_000),
      });
      if (!response.ok) {
        reply = { error: CHAT_ERROR };
      } else {
        const { answer, sources, stopped, is_unknown, history: nextHistory, test } = await response.json();
        if (typeof answer !== "string" || !Array.isArray(sources) || !Array.isArray(nextHistory)
          || (generatedTest && (!test || !Array.isArray(test.reasons)))) {
          reply = { error: CHAT_ERROR };
        } else {
          reply = { answer, sources, stopped, is_unknown, test };
          if (!RETRYABLE_STOPS.has(stopped)) history = generatedTest ? [...history, ...nextHistory] : nextHistory;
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
    }
  }

  function toggleSource(turnId, sourceId, expandedId) {
    setOpenSources((current) => ({ ...current, [turnId]: expandedId === sourceId ? null : sourceId }));
  }

  function showFootnote(turnId, sourceId, number) {
    setOpenSources((current) => ({ ...current, [turnId]: sourceId }));
    const footnote = document.getElementById("note-" + turnId + "-" + number);
    footnote?.focus({ preventScroll: true });
    footnote?.scrollIntoView({ block: "nearest" });
  }

  const turns = !pending
    ? conversation.turns
    : conversation.turns.at(-1)?.id === pending.id
      ? [...conversation.turns.slice(0, -1), pending]
      : [...conversation.turns, pending];
  const isWelcome = turns.length === 0;
  const busy = Boolean(pending) || generatingTest;
  const citedTurns = turns.filter((turn) => turn.reply?.sources?.length);
  const choices = [ALL_UNIVERSITIES, ...universities];

  return (
    <div className="app">
      <header className="masthead">
        <div className="masthead-inner">
          <div className="wordmark"><BrainMark /> <span>Zero Hallucinations</span></div>
          <div className="filter">
            <label htmlFor="university-filter">Searching</label>
            <select id="university-filter" aria-label="University filter" value={university}
              onChange={(event) => setUniversity(event.target.value)}>
              {choices.map(({ prefix, name_en, name_ar }) => (
                <option key={prefix || "all"} value={prefix}>{name_en} · {name_ar}</option>
              ))}
            </select>
          </div>
        </div>
      </header>

      <div className={"workspace" + (isWelcome ? " is-welcome" : "") + (citedTurns.length ? " has-sources" : "")}>
        <main className="chat" ref={chatRef}>
          {isWelcome ? (
            <div className="welcome-intro">
              <div className="welcome-description">
                <p>Ask about Saudi university admissions in Arabic or English. Get answers from official documents, with links to check them.</p>
                <p dir="rtl" lang="ar">إجابات من وثائق القبول الرسمية فقط، مع ذكر المصدر.</p>
              </div>
              <h1 className="welcome-heading">Admission answers you can check.</h1>
            </div>
          ) : (
            <div className="conversation" role="log" aria-label="Conversation">
              {turns.map((turn) => (
                <div className="turn" key={turn.id}>
                  <article className="question" aria-label="Your question">
                    <MessageText text={turn.question} />
                  </article>
                  {turn.reply ? (
                    <Reply
                      turn={turn}
                      busy={busy}
                      expandedId={openSources[turn.id]}
                      onPreview={(sourceId) => toggleSource(turn.id, sourceId, openSources[turn.id])}
                      onReference={(sourceId, number) => showFootnote(turn.id, sourceId, number)}
                      onRetry={() => ask(turn.question, {
                        selectedUniversity: turn.university,
                        retryId: turn.id,
                        generatedTest: turn.generatedTest,
                      })}
                    />
                  ) : <LoadingReply />}
                </div>
              ))}
            </div>
          )}
        </main>

        {citedTurns.length > 0 && <SourceRail turns={citedTurns} openSources={openSources} onPreview={toggleSource} />}

        <div className="composer-area">
          <form className="composer" onSubmit={(event) => { event.preventDefault(); ask(input); }}>
            {listFailed && (
              <div className="list-error" role="status">
                <span>The university list is unavailable.</span>
                <button type="button" className="retry" onClick={() => {
                  setListFailed(false);
                  setListAttempt((attempt) => attempt + 1);
                }}>Try again</button>
              </div>
            )}
            {testError && <p className="list-error" role="status">{testError}</p>}
            <label className="composer-label" htmlFor="question">Your question</label>
            <div className="composer-box">
              <textarea
                id="question"
                rows={1}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    ask(input);
                  }
                }}
                placeholder="Ask about admission…"
                dir="auto"
              />
              <div className="composer-actions">
                <div className="test-action">
                  <button className="hallucination-test" type="button" disabled={busy}
                    aria-describedby="hallucination-tooltip" onClick={startTest}>
                    Hallucination test
                  </button>
                  <span className="test-tooltip" id="hallucination-tooltip" role="tooltip">
                    Generates one admission question and checks the AI’s answer against a verified rule.
                  </span>
                </div>
                <button className="send" type="submit" disabled={busy || !input.trim()}>Send</button>
              </div>
            </div>
            <div className="composer-meta">
              {isWelcome && (
                <button className="byok-pill" type="button" disabled aria-label="BYOK (bring your own key), coming soon">
                  <span>BYOK</span><span>Coming soon</span>
                </button>
              )}
              <div className="composer-hint"><kbd>Enter</kbd> to send <span aria-hidden="true">·</span> <kbd>Shift + Enter</kbd> for a new line</div>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}

function withPercentages(text) {
  return text.split(PERCENTAGE).map((part, index) => (
    index % 2 ? <bdi dir="ltr" key={index}>{part}</bdi> : part
  ));
}

function MessageText({ text, sources = [], onReference }) {
  const sourceNumbers = new Map(sources.map((source, index) => [source.id, index + 1]));
  const firstLetter = text.match(/\p{Letter}/u)?.[0];
  const language = firstLetter && /\p{Script=Arabic}/u.test(firstLetter) ? "ar" : undefined;
  return (
    <div className="message-text" dir="auto" lang={language}>
      {text.split(INLINE_REFERENCE).map((part, index) => {
        const ids = index % 2 ? part.slice(1, -1).split(",").map((id) => id.trim()) : [];
        if (ids.length && ids.every((id) => sourceNumbers.has(id))) {
          return (
            <bdi className="references" dir="ltr" key={index}>
              {ids.map((id, position) => {
                const number = sourceNumbers.get(id);
                return <button type="button" className="reference" key={position} aria-label={"Show source " + number}
                  onClick={() => onReference(id, number)}>[{number}]</button>;
              })}
            </bdi>
          );
        }
        return <span key={index}>{withPercentages(part)}</span>;
      })}
    </div>
  );
}

function LoadingReply() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const timer = setInterval(() => setSeconds(Math.floor((performance.now() - start) / 1000)), 250);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="reply loading" role="status">
      <div className="loading-label">
        <span>Searching the official documents…</span><span className="elapsed" aria-hidden="true">{seconds}s</span>
      </div>
      <div className="loading-track" aria-hidden="true" />
    </div>
  );
}

function Reply({ turn, busy, expandedId, onPreview, onReference, onRetry }) {
  const { reply } = turn;
  const warning = RETRYABLE_STOPS.has(reply.stopped);
  const unknown = reply.is_unknown || reply.stopped === "guardrail";
  const appearance = reply.error ? "error" : warning ? "warning" : unknown ? "unknown" : "";
  const label = reply.error ? "Couldn’t connect" : warning ? "Search ended early" : unknown ? "Not in the official documents" : "";
  const sources = reply.sources || [];
  const documents = new Set(sources.map(({ label, url }) => url || label)).size;

  return (
    <article className={"reply" + (appearance ? " " + appearance : "")} aria-label="Assistant reply">
      {label && <p className="reply-label">{label}</p>}
      {!label && documents > 0 && (
        <p className="reply-label">Answer from {documents} official {documents === 1 ? "document" : "documents"}</p>
      )}
      <div className="answer"><MessageText text={reply.error || reply.answer} sources={sources} onReference={onReference} /></div>
      {reply.test && <TestResult test={reply.test} />}
      {(reply.error || warning) && <button className="retry" type="button" disabled={busy} onClick={onRetry}>Try again</button>}
      {sources.length > 0 && (
        <section className="footnotes" aria-label="Official sources">
          <h3>Sources</h3>
          <SourceList turn={turn} expandedId={expandedId} onPreview={onPreview} />
        </section>
      )}
    </article>
  );
}

function TestResult({ test }) {
  const sourceUrl = officialLink(test.source.url);
  return (
    <section className="test-result" aria-label="Hallucination test result">
      <p className="test-result-heading">
        Hallucination test <strong className="test-verdict" data-verdict={test.verdict}>{test.verdict}</strong>
      </p>
      {test.reasons.length > 0 ? (
        <ul>{test.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul>
      ) : <p>The grader reported no issues.</p>}
      <p className="test-source">
        Verified minimum <strong>{test.expected}</strong>
        {sourceUrl && (
          <> · <a href={sourceUrl.href} target="_blank" rel="noopener noreferrer">{test.source.label}</a></>
        )}
        {test.source.page && <> · PDF page {test.source.page}</>}
      </p>
    </section>
  );
}

function SourceRail({ turns, openSources, onPreview }) {
  return (
    <aside className="source-rail" aria-labelledby="rail-heading">
      <div className="rail-heading"><h2 id="rail-heading">Sources</h2><span>This conversation</span></div>
      <div className="rail-body">
        {turns.map((turn) => {
          const expandedId = openSources[turn.id] === undefined ? turn.reply.sources[0].id : openSources[turn.id];
          return (
            <section className="rail-group" key={turn.id} aria-label="Sources for question">
              <h3 dir="auto">{turn.question}</h3>
              <SourceList turn={turn} expandedId={expandedId} inRail
                onPreview={(sourceId) => onPreview(turn.id, sourceId, expandedId)} />
            </section>
          );
        })}
      </div>
    </aside>
  );
}

function officialLink(value) {
  try {
    const url = new URL(value);
    return ["https:", "http:"].includes(url.protocol) ? url : null;
  } catch {
    return null;
  }
}

function SourceList({ turn, expandedId, onPreview, inRail = false }) {
  return (
    <ol className="source-list">
      {turn.reply.sources.map((source, index) => {
        const number = index + 1;
        const title = source.label.replaceAll("_", " ");
        const url = officialLink(source.url);
        const expanded = expandedId === source.id;
        const rowId = (inRail ? "rail-" : "note-") + turn.id + "-" + number;
        const excerptId = rowId + "-excerpt";
        return (
          <li key={source.id} id={rowId} tabIndex={inRail ? undefined : -1} data-source-id={source.id}>
            <div className="source-row">
              <span className="source-number" aria-hidden="true">{number}.</span>
              <div className="source-title" dir="ltr">
                {url ? (
                  <a href={source.url} target="_blank" rel="noopener noreferrer" title={source.id}>
                    <span>{title}</span><span aria-hidden="true"> ↗</span>
                  </a>
                ) : <span title={source.id}>{title}</span>}
                <small>{url?.hostname || "Official link unavailable"}</small>
              </div>
              {source.text && (
                <button type="button" className="excerpt-button" aria-expanded={expanded} aria-controls={excerptId}
                  aria-label={(expanded ? "Hide" : "Show") + " source " + number + " excerpt"}
                  onClick={() => onPreview(source.id)}>
                  <span aria-hidden="true">{expanded ? "▴" : "▾"}</span>
                </button>
              )}
            </div>
            {source.text && (
              <blockquote className="excerpt" id={excerptId} hidden={!expanded}>
                <MessageText text={source.text} />
              </blockquote>
            )}
          </li>
        );
      })}
    </ol>
  );
}

const BRAIN_RIGHT = "M100 40C112 32 130 34 136 44C150 42 160 54 156 66C168 72 170 88 160 96C168 106 164 122 152 126C152 140 138 150 124 146C118 156 104 158 100 152Z";

function BrainMark() {
  return (
    <svg className="brain-mark" viewBox="0 0 220 220" aria-hidden="true">
      <g transform="translate(110 110) scale(1.45) translate(-112 -96)">
        <defs><clipPath id="v7-brain-right"><path d={BRAIN_RIGHT} /></clipPath></defs>
        <path fill="#1F2A44" d="M100 40C88 32 70 34 64 44C50 42 40 54 44 66C32 72 30 88 40 96C32 106 36 122 48 126C48 140 62 150 76 146C82 156 96 158 100 152Z" />
        <path fill="none" stroke="#C9D4F2" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round"
          d="M100 60H84L76 52M100 76H68M100 92H88L80 100H58M100 110H74M100 126H90L82 134M92 60V48" />
        <g fill="#1F2A44" stroke="#C9D4F2" strokeWidth="1.92">
          <circle cx="76" cy="52" r="3.2" /><circle cx="66" cy="76" r="3.2" />
          <circle cx="56" cy="100" r="3.2" /><circle cx="72" cy="110" r="3.2" />
          <circle cx="80" cy="136" r="3.2" /><circle cx="92" cy="46" r="3.2" />
        </g>
        <path fill="#3F5FE0" d="M91 80h4a5.5 5.5 0 0 1 0 11h-4zM91 95h4a5.5 5.5 0 0 1 0 11h-4z" />
        <g clipPath="url(#v7-brain-right)">
          <rect x="100" y="28" width="72" height="58" fill="#F2C3CD" />
          <rect x="100" y="86" width="72" height="30" fill="#F4DD72" />
          <rect x="100" y="116" width="72" height="46" fill="#3F5FE0" />
        </g>
        <path fill="none" stroke="#1F2A44" strokeWidth="2" strokeLinecap="round"
          d="M108 52C118 42 132 48 128 58C124 66 112 62 116 72M134 60C146 56 156 68 148 78M108 86C120 78 134 86 128 96C122 104 140 106 148 98M110 114C122 106 134 116 126 124C120 130 132 138 142 130M146 110C154 114 156 124 150 130M108 138C116 132 126 140 120 148" />
        <path d={BRAIN_RIGHT} fill="none" stroke="#1F2A44" strokeWidth="2.6" strokeLinejoin="round" />
        <path d="M100 40V152" stroke="#1F2A44" strokeWidth="3" />
        <g fill="#F2C3CD">
          <rect x="150" y="46" width="6" height="6" opacity=".95" />
          <rect x="174" y="44" width="4" height="4" opacity=".6" />
          <rect x="162" y="62" width="5" height="5" opacity=".75" />
          <rect x="182" y="62" width="3" height="3" opacity=".35" />
          <rect x="188" y="90" width="3" height="3" opacity=".25" />
          <rect x="156" y="74" width="36" height="1.6" opacity=".6" />
        </g>
        <g fill="#F4DD72">
          <rect x="158" y="40" width="5" height="5" opacity=".85" />
          <rect x="184" y="52" width="4" height="4" opacity=".45" />
          <rect x="192" y="70" width="3" height="3" opacity=".25" />
          <rect x="164" y="82" width="5" height="5" opacity=".7" />
          <rect x="170" y="116" width="4" height="4" opacity=".5" />
          <rect x="150" y="104" width="26" height="1.6" opacity=".7" />
        </g>
        <g fill="#3F5FE0">
          <rect x="166" y="50" width="6" height="4" opacity=".8" />
          <rect x="172" y="66" width="6" height="3" opacity=".55" />
          <rect x="176" y="86" width="4" height="4" opacity=".45" />
          <rect x="158" y="120" width="5" height="5" opacity=".8" />
          <rect x="180" y="124" width="3" height="3" opacity=".3" />
          <rect x="152" y="56" width="30" height="1.6" opacity=".7" />
          <rect x="160" y="112" width="22" height="1.4" opacity=".4" />
        </g>
      </g>
    </svg>
  );
}
