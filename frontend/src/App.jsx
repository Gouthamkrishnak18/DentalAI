import { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const STORAGE_KEY = "dentalai_chat_history_v1";

const QUICK_PROMPTS = [
  "Why does my tooth hurt when drinking cold water?",
  "Why do my gums bleed when I brush?",
  "What happens during a root canal treatment?",
  "How should I care for a young child's teeth?",
  "What are your clinic hours and consultation fee?",
  "My face is swelling rapidly and I have trouble swallowing.",
];

export default function App() {
  const [messages, setMessages] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const [clinicInfo, setClinicInfo] = useState({ verified: false, profile: {}, hours: [], services: [] });
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    async function loadMeta() {
      try {
        const [hRes, pRes, hrRes, sRes] = await Promise.all([
          fetch(`${API_BASE}/health`),
          fetch(`${API_BASE}/clinic/profile`),
          fetch(`${API_BASE}/clinic/hours`),
          fetch(`${API_BASE}/clinic/services`),
        ]);
        if (hRes.ok) setHealth(await hRes.json());
        const [profile, hours, services] = await Promise.all([
          pRes.ok ? pRes.json() : { verified: false, profile: {} },
          hrRes.ok ? hrRes.json() : { hours: [] },
          sRes.ok ? sRes.json() : { services: [] },
        ]);
        setClinicInfo({
          verified: Boolean(profile.verified),
          profile: profile.profile || {},
          hours: hours.hours || [],
          services: services.services || [],
        });
      } catch {
        setHealth(null);
      }
    }
    loadMeta();
  }, []);

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setError("");
    const userMsg = { id: crypto.randomUUID(), role: "user", content: trimmed, ts: Date.now() };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, top_k: 3 }),
      });
      if (!res.ok) throw new Error(`Backend returned HTTP ${res.status}`);
      const data = await res.json();
      const botMsg = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer,
        isEmergency: data.is_emergency,
        emergencyBanner: data.emergency_banner,
        sources: data.sources || [],
        usedLocalModel: data.used_local_model,
        ragBackend: data.rag_backend,
        ts: Date.now(),
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      setError(`Could not reach local DentalAI backend (${err.message}). Make sure FastAPI is running on port 8000.`);
    } finally {
      setLoading(false);
    }
  }

  function clearHistory() {
    setMessages([]);
    localStorage.removeItem(STORAGE_KEY);
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">D</div>
          <div>
            <h1>DentalAI</h1>
            <p className="subtitle">Local Patient Assistant</p>
          </div>
        </div>

        <section className="card">
          <h2>System Status</h2>
          {health ? (
            <ul className="status-list">
              <li>
                <span className="dot dot-ok" /> Local API connected
              </li>
              <li>
                <span className={`dot ${health.model_loaded ? "dot-ok" : "dot-warn"}`} />
                {health.model_loaded ? "Fine-tuned LFM2.5-230M loaded" : "RAG-only mode (weights pending)"}
              </li>
              <li>
                <span className="dot dot-ok" /> RAG: {health.rag_backend}
              </li>
              <li>
                <span className={`dot ${health.clinic_records_loaded ? "dot-ok" : "dot-warn"}`} />
                {health.clinic_records_loaded ? "Clinic DB verified" : "No clinic DB loaded"}
              </li>
            </ul>
          ) : (
            <p className="muted">Backend offline — start FastAPI on port 8000.</p>
          )}
        </section>

        <section className="card">
          <h2>Clinic Information</h2>
          {clinicInfo.verified ? (
            <div className="clinic-details">
              <p className="clinic-name">{clinicInfo.profile.clinic_name?.value}</p>
              {clinicInfo.profile.phone && <p className="muted">Phone: {clinicInfo.profile.phone.value}</p>}
              {clinicInfo.hours.length > 0 && (
                <div className="hours">
                  <h3>Hours</h3>
                  {clinicInfo.hours.slice(0, 4).map((h) => (
                    <div className="hour-row" key={h.day_of_week}>
                      <span>{h.day_of_week}</span>
                      <span>{h.is_closed ? "Closed" : `${h.open_time}–${h.close_time}`}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <p className="muted">
              No verified clinic records loaded. DentalAI will explicitly state when clinic details cannot be verified.
            </p>
          )}
        </section>

        <section className="card safety-note">
          <h2>Emergency &amp; Safety</h2>
          <p>
            Educational information only — not a diagnosis or prescription. For breathing/swallowing difficulty,
            spreading facial swelling, uncontrolled bleeding, or serious trauma, seek immediate emergency medical care.
          </p>
        </section>

        <button className="btn-secondary" onClick={clearHistory} disabled={messages.length === 0}>
          Clear Chat History
        </button>
      </aside>

      <main className="chat-pane">
        <header className="chat-header">
          <div>
            <h2>Patient Oral Health Q&amp;A</h2>
            <p className="muted">100% local · Zero external AI APIs · Simple English</p>
          </div>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty-state">
              <h3>Ask a dental question</h3>
              <p className="muted">
                Learn about symptoms, treatments, preventive care, clinic information, or urgent warning signs.
              </p>
              <div className="quick-grid">
                {QUICK_PROMPTS.map((prompt) => (
                  <button key={prompt} className="quick-chip" onClick={() => sendMessage(prompt)}>
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => (
            <article key={m.id} className={`msg msg-${m.role}`}>
              <div className="msg-label">{m.role === "user" ? "You" : "DentalAI"}</div>
              {m.isEmergency && m.emergencyBanner && (
                <div className="emergency-banner" role="alert">
                  {m.emergencyBanner}
                </div>
              )}
              <div className="msg-body">{m.content}</div>
              {m.role === "assistant" && m.sources?.length > 0 && (
                <details className="sources">
                  <summary>Sources ({m.sources.length})</summary>
                  <ul>
                    {m.sources.map((s) => (
                      <li key={s.chunk_id}>
                        <strong>[{s.domain}] {s.source}</strong> (score {s.score})
                        <p>{s.excerpt}…</p>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </article>
          ))}

          {loading && <div className="muted typing">Checking local knowledge base…</div>}
          {error && <div className="error-box">{error}</div>}
          <div ref={bottomRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage(input);
          }}
        >
          <input
            type="text"
            placeholder="Describe a dental question or symptom in plain English…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </main>
    </div>
  );
}
