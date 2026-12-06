import { ArrowRight, FlaskConical, History, ImagePlus, Leaf, ScanLine, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { analyze, getHistory, getModel, type Diagnosis, type Model } from "./api";
import "./style.css";

const reportDate = new Intl.DateTimeFormat("fr-MA", {
  dateStyle: "medium",
  timeStyle: "short",
});

function App() {
  const [image, setImage] = useState<File>();
  const [preview, setPreview] = useState("");
  const [plot, setPlot] = useState("");
  const [model, setModel] = useState<Model>();
  const [result, setResult] = useState<Diagnosis>();
  const [history, setHistory] = useState<Diagnosis[]>([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [connectionError, setConnectionError] = useState("");
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function refresh() {
    try {
      const [currentModel, previous] = await Promise.all([getModel(), getHistory()]);
      setModel(currentModel);
      setHistory(previous);
      setConnectionError("");
    } catch (cause) {
      setConnectionError(String((cause as Error).message));
    }
  }

  useEffect(() => { void refresh(); }, []);

  useEffect(() => {
    if (!image) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(image);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);

  function select(file?: File) {
    if (!file || pending) return;
    if (!/\.(jpe?g|png|webp)$/i.test(file.name) || file.size > 8 * 1024 * 1024) {
      setError("Choisissez une photo JPEG, PNG ou WebP de 8 Mio maximum.");
      return;
    }
    setImage(file);
    setResult(undefined);
    setError("");
  }

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!image || pending) return;
    setPending(true);
    setResult(undefined);
    setError("");
    try {
      const diagnosis = await analyze(image, plot);
      setResult(diagnosis);
      setHistory((previous) => [diagnosis, ...previous].slice(0, 30));
      setModel(diagnosis.model);
      setConnectionError("");
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setPending(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="frame topbar-content">
          <a href="#analyse" className="brand"><span><Leaf aria-hidden /></span>AgriPredict</a>
          <nav aria-label="Navigation">
            <a href="#analyse"><ScanLine aria-hidden /> Analyse</a>
            <a href="#historique"><History aria-hidden /> Historique</a>
          </nav>
        </div>
      </header>
      <main className="frame">
        <section className="intro" id="analyse">
          <div>
            <h1>Analyse foliaire</h1>
            <p>Importez une photo de feuille de tomate pour obtenir une prédiction.</p>
          </div>
          {model && <span className={`status ${model.mode}`}>
            {model.mode === "demo" ? <FlaskConical size={16} aria-hidden /> : <span className="dot" />}
            {model.mode === "demo" ? "Mode simulation" : model.mode === "trained" ? "Modèle actif" : "Modèle indisponible"}
          </span>}
        </section>

        {connectionError && <div className="notice" role="alert">
          {connectionError} <button type="button" onClick={() => void refresh()}>Réessayer</button>
        </div>}
        {model?.mode === "demo" && <p className="notice">La simulation renvoie un exemple fixe pour tester le parcours.</p>}
        {model?.mode === "unavailable" && <p className="notice">Chargez un artefact entraîné sur le serveur pour lancer une véritable analyse.</p>}

        <div className="workspace">
          <form className="panel" onSubmit={submit} aria-labelledby="photo-title">
            <h2 id="photo-title">Photo à analyser</h2>
            <input ref={input} type="file" accept=".jpg,.jpeg,.png,.webp" hidden
              onChange={(event) => {
                select(event.currentTarget.files?.[0]);
                event.currentTarget.value = "";
              }} />
            <div className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                select(event.dataTransfer.files[0]);
              }}>
              {preview && image ? <>
                <img className="preview" src={preview} alt="Feuille sélectionnée" />
                <button className="remove" type="button" disabled={pending} aria-label="Retirer la photo"
                  onClick={() => { setImage(undefined); setResult(undefined); setError(""); }}><X size={18} /></button>
                <div className="file-name">{image.name}</div>
              </> : <button type="button" className="select" onClick={() => input.current?.click()}>
                <span className="upload-icon"><ImagePlus aria-hidden /></span>
                <strong>Choisir une photo</strong>
                <span>Ou glissez-la ici · JPEG, PNG, WebP · 8 Mio max.</span>
              </button>}
            </div>
            <label htmlFor="plot">Parcelle <span>facultatif</span></label>
            <input id="plot" value={plot} onChange={(event) => setPlot(event.target.value)}
              maxLength={100} placeholder="Ex. Serre 2" disabled={pending} />
            {error && <p className="error" role="alert">{error}</p>}
            <button type="submit" className="primary" disabled={!image || pending || model?.mode === "unavailable"}>
              {pending ? "Analyse en cours…" : "Analyser la photo"} <ArrowRight size={18} aria-hidden />
            </button>
          </form>

          <section className="panel result" aria-labelledby="result-title" aria-live="polite">
            <h2 id="result-title">Résultat</h2>
            {result ? <div className="outcome">
              <div className="result-icon"><Leaf aria-hidden /></div>
              <p className="result-type">{result.model.mode === "demo" ? "Simulation" : result.uncertain ? "Analyse incertaine" : "Prédiction"}</p>
              <h3>{result.label}</h3>
              {result.confidence !== null && <div className="score">
                <span>Score du modèle</span>
                <strong>{Math.round(result.confidence * 100)} %</strong>
                <progress value={result.confidence} max={1} aria-label="Score du modèle" />
              </div>}
              <dl>
                <dt>Modèle</dt><dd>{result.model.name} · {result.model.version}</dd>
                {result.plot && <><dt>Parcelle</dt><dd>{result.plot}</dd></>}
              </dl>
            </div> : <div className="empty-result">
              <ScanLine size={34} aria-hidden />
              <p>{pending ? "La photo est en cours d’analyse." : "La prédiction s’affichera ici après l’analyse."}</p>
            </div>}
          </section>
        </div>

        <section className="panel history" id="historique" aria-labelledby="history-title">
          <h2 id="history-title">Historique des analyses</h2>
          {history.length ? <div className="table-wrap"><table>
            <thead><tr><th>Photo</th><th>Parcelle</th><th>Résultat</th><th>Modèle</th><th>Date</th></tr></thead>
            <tbody>{history.map((row) => <tr key={row.id}>
              <td>{row.filename}</td><td>{row.plot || "—"}</td>
              <td>{row.label}{row.model.mode === "demo" && <small>Simulation</small>}{row.uncertain && <small>Incertaine</small>}</td>
              <td>{row.model.version}</td><td>{reportDate.format(new Date(row.created_at))}</td>
            </tr>)}</tbody>
          </table></div> : <p className="history-empty">{connectionError ? "Historique indisponible." : "Les dernières analyses apparaîtront ici."}</p>}
        </section>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
