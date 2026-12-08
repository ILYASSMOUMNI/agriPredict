import { Activity, ArrowRight, BarChart3, FlaskConical, History, ImagePlus, Leaf, MapPin, ScanLine, Video, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { analyze, generateLlmPlan, getGuidance, getHistory, getModel, getPlots, type AgronomicAdvice, type Diagnosis, type Model, type Plot } from "./api";
import { AnalysisDialog, dateText, ModelCard, PlotWorkspace, scoreText } from "./followup";
import { Surveillance } from "./surveillance";
import { Operations } from "./operations";
import "./style.css";

function App() {
  const [image, setImage] = useState<File>();
  const [preview, setPreview] = useState("");
  const [plot, setPlot] = useState("");
  const [model, setModel] = useState<Model>();
  const [result, setResult] = useState<Diagnosis>();
  const [advice, setAdvice] = useState<AgronomicAdvice>();
  const [planBusy, setPlanBusy] = useState(false);
  const [history, setHistory] = useState<Diagnosis[]>([]);
  const [plots, setPlots] = useState<Plot[]>([]);
  const [refreshKey, setRefreshKey] = useState(0);
  const [opened, setOpened] = useState("");
  const [historyPlot, setHistoryPlot] = useState("");
  const [historyResult, setHistoryResult] = useState("");
  const [historyLimit, setHistoryLimit] = useState(10);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [connectionError, setConnectionError] = useState("");
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function refresh() {
    try {
      const [currentModel, previous, plotList] = await Promise.all([getModel(), getHistory(), getPlots()]);
      setModel(currentModel);
      setHistory(previous);
      setPlots(plotList);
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
    setAdvice(undefined);
    setError("");
  }

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!image || pending) return;
    setPending(true);
    setResult(undefined);
    setAdvice(undefined);
    setError("");
    try {
      const diagnosis = await analyze(image, plot);
      setResult(diagnosis);
      setPlanBusy(true);
      void generateLlmPlan(diagnosis.id)
        .then(updated => { if (updated.guidance) setAdvice(updated.guidance); })
        .catch(() => getGuidance(diagnosis.class_id, diagnosis.uncertain).then(setAdvice).catch(() => undefined))
        .finally(() => setPlanBusy(false));
      setHistory((previous) => [diagnosis, ...previous].slice(0, 100));
      setRefreshKey(count => count + 1);
      setModel(diagnosis.model);
      setConnectionError("");
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setPending(false);
    }
  }

  const filteredHistory = history.filter(row =>
    (!historyPlot || row.plot === historyPlot) &&
    (!historyResult || (historyResult === "uncertain" ? row.uncertain : !row.uncertain && row.class_id === historyResult)));
  const visibleHistory = historyLimit > 0 ? filteredHistory.slice(0, historyLimit) : filteredHistory;
  const historyPlots = [...new Set(history.flatMap(row => row.plot ? [row.plot] : []))].sort();

  return (
    <>
      <header className="topbar">
        <div className="frame topbar-content">
          <a href="#analyse" className="brand"><span><Leaf aria-hidden /></span>AgriPredict</a>
          <nav aria-label="Navigation">
            <a href="#analyse"><ScanLine aria-hidden /> Analyse</a>
            <a href="#historique"><History aria-hidden /> Historique</a>
            <a href="#parcelles"><MapPin aria-hidden /> Parcelles</a>
            <a href="#surveillance"><Video aria-hidden /> Surveillance</a>
            <a href="#modele"><BarChart3 aria-hidden /> Modèle</a>
            <a href="#mlops"><Activity aria-hidden /> MLOps</a>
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
            <input id="plot" list="capture-plots" value={plot} onChange={(event) => setPlot(event.target.value)}
              maxLength={100} placeholder="Ex. Serre 2" disabled={pending} />
            <datalist id="capture-plots">{plots.map(item => <option key={item.id} value={item.name} />)}</datalist>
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
                <strong>{scoreText(result.confidence)}</strong>
                <progress value={result.confidence} max={1} aria-label="Score du modèle" />
              </div>}
              <dl>
                <dt>Modèle</dt><dd>{result.model.name} · {result.model.version}</dd>
                {result.plot && <><dt>Parcelle</dt><dd>{result.plot}</dd></>}
              </dl>
              {planBusy && !advice && <p className="muted">Préparation du plan d’action…</p>}
              {advice && <div className={`advice-box urgency-${advice.urgency}`}>
                <div className="advice-head">
                  <strong>Plan d’action agronomique</strong>
                  <span className={`urgency ${advice.urgency}`}>{advice.urgency_label}</span>
                </div>
                <p>{advice.summary}</p>
                <ul>{advice.immediate_actions.slice(0, 3).map(step => <li key={step}>{step}</li>)}</ul>
              </div>}
              <button type="button" className="secondary" onClick={() => setOpened(result.id)}>Ouvrir la fiche de suivi <ArrowRight size={16} aria-hidden /></button>
            </div> : <div className="empty-result">
              <ScanLine size={34} aria-hidden />
              <p>{pending ? "La photo est en cours d’analyse." : "La prédiction s’affichera ici après l’analyse."}</p>
            </div>}
          </section>
        </div>

        <section className="panel history" id="historique" aria-labelledby="history-title">
          <h2 id="history-title">Historique des analyses</h2>
          {history.length > 0 && <div className="filter-row">
            <label>Filtrer par parcelle<select value={historyPlot} onChange={event => setHistoryPlot(event.target.value)}>
              <option value="">Toutes les parcelles</option>{historyPlots.map(name => <option key={name}>{name}</option>)}
            </select></label>
            <label>Filtrer par résultat<select value={historyResult} onChange={event => setHistoryResult(event.target.value)}>
              <option value="">Tous les résultats</option><option value="healthy">Feuille saine</option>
              <option value="early_blight">Alternariose</option><option value="late_blight">Mildiou</option>
              <option value="leaf_mold">Moisissure des feuilles</option><option value="uncertain">Analyse incertaine</option>
            </select></label>
            <label>Nombre affiché<select value={historyLimit} onChange={event => setHistoryLimit(Number(event.target.value))}>
              <option value={5}>5 dernières</option>
              <option value={10}>10 dernières</option>
              <option value={25}>25 dernières</option>
              <option value={50}>50 dernières</option>
              <option value={0}>Toutes ({filteredHistory.length})</option>
            </select></label>
          </div>}
          {visibleHistory.length ? <>
          {filteredHistory.length > visibleHistory.length && (
            <p className="muted" style={{ marginBottom: 10 }}>
              Affichage de {visibleHistory.length} sur {filteredHistory.length} analyses.
            </p>
          )}
          <div className="table-wrap"><table>
            <thead><tr><th>Photo</th><th>Parcelle</th><th>Résultat</th><th>Modèle</th><th>Date</th><th>Suivi</th></tr></thead>
            <tbody>{visibleHistory.map((row) => <tr key={row.id}>
              <td>{row.filename}</td><td>{row.plot || "—"}</td>
              <td>{row.label}{row.model.mode === "demo" && <small>Simulation</small>}{row.uncertain && <small>Incertaine</small>}</td>
              <td title={row.model.version || undefined}>{row.model.version?.slice(0, 8)}</td>
              <td>{dateText(row.created_at)}</td>
              <td><button type="button" className="text-button" onClick={() => setOpened(row.id)}>Ouvrir</button></td>
            </tr>)}</tbody>
          </table></div></> : <p className="history-empty">
            {connectionError ? "Historique indisponible." : history.length ? "Aucune analyse ne correspond aux filtres." : "Les dernières analyses apparaîtront ici."}
          </p>}
        </section>
        <PlotWorkspace plots={plots} refreshKey={refreshKey} onCreate={item => setPlots(items => [...items, item])} onOpen={setOpened} />
        <Surveillance model={model} onOpenAnalysis={setOpened} />
        <ModelCard model={model} />
        <Operations />
      </main>
      {opened && <AnalysisDialog key={opened} id={opened} plots={plots} activeModel={model} onClose={() => setOpened("")}
        onSaved={item => {
          setHistory(rows => rows.map(row => row.id === item.diagnosis.id ? item.diagnosis : row));
          setRefreshKey(count => count + 1);
        }} />}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
