import { useState } from "react";

// sample sentences for trying quickly
const tryThese = [
  "Rahul Sharma works at Google in Bangalore.",
  "Priya Patel joined Microsoft last year and moved to Hyderabad.",
  "The meeting in New Delhi was attended by Amit Kumar on 28 December 2026.",
];

// different colour for each label, easy to see in result
const labelColors = {
  PERSON: "#ffe0b2",
  ORG: "#bbdefb",
  LOC: "#c8e6c9",
  DATE: "#f8bbd0",
};

export default function App() {
  const [sentence, setSentence] = useState(tryThese[0]);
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
        body: JSON.stringify({ text: sentence }),
      });
      const data = await res.json();

      if (!res.ok) {
        setError(data.error || "Something went wrong");
        return;
      }
      setEntities(data.entities);
    } catch (err) {
      // mostly this error comes when Flask is not running
      setError("Backend is not running. Start Flask on port 5000 first.");
    } finally {
      setLoading(false);
    }
  }

  // making highlighted sentence using start/end positions from backend
  function highlightedText() {
    if (entities.length === 0) return sentence;

    const parts = [];
    let last = 0;

    entities.forEach((entity, i) => {
      parts.push(sentence.slice(last, entity.start));
      parts.push(
        <mark
          key={i}
          style={{ background: labelColors[entity.label] || "#eee" }}
          title={entity.label}
        >
          {sentence.slice(entity.start, entity.end)}
          <small> {entity.label}</small>
        </mark>
      );
      last = entity.end;
    });

    parts.push(sentence.slice(last));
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
        value={sentence}
        onChange={(e) => setSentence(e.target.value)}
        placeholder="Type a sentence here..."
      />

      <div className="buttons">
        <button onClick={findEntities} disabled={loading || !sentence.trim()}>
          {loading ? "Finding..." : "Find Entities"}
        </button>
      </div>

      <div className="samples">
        <p>Try a sample:</p>
        {tryThese.map((sample) => (
          <button
            key={sample}
            className="sample-btn"
            onClick={() => setSentence(sample)}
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
