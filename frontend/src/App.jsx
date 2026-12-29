import { useState } from "react";

const samples = [
  "Rahul Sharma works at Google in Bangalore.",
  "Priya Patel joined Microsoft last year and moved to Hyderabad.",
  "The meeting in New Delhi was attended by Amit Kumar on 28 December 2026.",
];

const colors = {
  PERSON: "#ffe0b2",
  ORG: "#bbdefb",
  LOC: "#c8e6c9",
  DATE: "#f8bbd0",
};

export default function App() {
  const [text, setText] = useState(samples[0]);
  const [entities, setEntities] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function findEntities() {
    setLoading(true);
    setError("");
    setEntities([]);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();

      if (!res.ok) {
        setError(data.error || "Something went wrong");
        return;
      }
      setEntities(data.entities);
    } catch (err) {
      setError("Backend is not running. Start Flask on port 5000 first.");
    } finally {
      setLoading(false);
    }
  }

  // build highlighted text from entity positions
  function highlightedText() {
    if (entities.length === 0) return text;

    const parts = [];
    let last = 0;

    entities.forEach((entity, i) => {
      parts.push(text.slice(last, entity.start));
      parts.push(
        <mark
          key={i}
          style={{ background: colors[entity.label] || "#eee" }}
          title={entity.label}
        >
          {text.slice(entity.start, entity.end)}
          <small> {entity.label}</small>
        </mark>
      );
      last = entity.end;
    });

    parts.push(text.slice(last));
    return parts;
  }

  return (
    <div className="page">
      <h1>Named Entity Recognition</h1>
      <p className="subtitle">
        Finds person names, companies, places and dates in a sentence.
      </p>

      <textarea
        rows="4"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Type a sentence here..."
      />

      <div className="buttons">
        <button onClick={findEntities} disabled={loading || !text.trim()}>
          {loading ? "Finding..." : "Find Entities"}
        </button>
      </div>

      <div className="samples">
        <p>Try a sample:</p>
        {samples.map((sample) => (
          <button
            key={sample}
            className="sample-btn"
            onClick={() => setText(sample)}
          >
            {sample}
          </button>
        ))}
      </div>

      {error && <p className="error">{error}</p>}

      {entities.length > 0 && (
        <div className="result">
          <h2>Result</h2>
          <p className="highlighted">{highlightedText()}</p>

          <ul>
            {entities.map((entity, i) => (
              <li key={i}>
                <b>{entity.text}</b> — {entity.label}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
