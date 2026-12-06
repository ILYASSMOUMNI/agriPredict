import { Camera, ChevronRight, FileDown, Plus, ScanSearch, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  analysisPhoto, analysisReport, createPlot, getAnalysis, getEvaluation, getModelComparison, getPlot, loadExplanation, saveReview,
  type AnalysisDetail, type Evaluation, type Model, type ModelBenchmark, type Plot, type PlotDetail, type ReviewStatus,
} from "./api";

export const reviewLabels: Record<ReviewStatus, string> = {
  pending: "À vérifier",
  monitor: "À surveiller",
  resolved: "Clôturée",
};

const classLabels: Record<string, string> = {
  healthy: "Feuille saine", early_blight: "Alternariose", late_blight: "Mildiou", leaf_mold: "Moisissure des feuilles",
};

export const dateText = (date: string) =>
  new Intl.DateTimeFormat("fr-MA", { dateStyle: "medium", timeStyle: "short" }).format(new Date(date));

const scoreFormat = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 2 });
export function scoreText(score: number) {
  return score < 1 && score >= 0.99995 ? "> 99,99 %" : scoreFormat.format(score);
}

export function PlotWorkspace({ plots, refreshKey, onCreate, onOpen }: {
  plots: Plot[]; refreshKey: number; onCreate: (plot: Plot) => void; onOpen: (id: string) => void;
}) {
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [location, setLocation] = useState("");
  const [description, setDescription] = useState("");
  const [selected, setSelected] = useState("");
  const [detail, setDetail] = useState<PlotDetail>();
  const [chosen, setChosen] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!selected) return;
    let active = true;
    setError("");
    getPlot(selected).then(
      value => { if (active) setDetail(value); },
      cause => { if (active) setError(cause.message); },
    );
    return () => { active = false; };
  }, [selected, refreshKey]);

  async function create(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const plot = await createPlot({ name, location, description });
      onCreate(plot);
      setSelected(plot.id);
      setChosen([]);
      setDetail(undefined);
      setCreating(false);
      setName("");
      setLocation("");
      setDescription("");
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const scans = detail?.analyses ?? [];
  const comparison = chosen.map(id => scans.find(item => item.diagnosis.id === id))
    .filter((item): item is AnalysisDetail => Boolean(item))
    .sort((a, b) => a.diagnosis.created_at.localeCompare(b.diagnosis.created_at));
  const counts = Object.entries(classLabels).map(([id, label]) => ({
    label, count: scans.filter(item =>
      item.diagnosis.class_id === id && item.diagnosis.model.mode === "trained" && !item.diagnosis.uncertain).length,
  }));

  return <section className="panel work-section" id="parcelles">
    <div className="section-heading">
      <h2>Suivi des parcelles</h2>
      <button className="secondary" type="button" onClick={() => setCreating(value => !value)}>
        <Plus size={17} aria-hidden /> {creating ? "Fermer" : "Nouvelle parcelle"}
      </button>
    </div>
    {creating && <form onSubmit={create} className="edit-box">
      <div className="form-columns">
        <label>Nom<input autoFocus required value={name} maxLength={100} onChange={event => setName(event.target.value)} placeholder="Serre 2" /></label>
        <label>Emplacement<input value={location} maxLength={160} onChange={event => setLocation(event.target.value)} placeholder="Facultatif" /></label>
      </div>
      <label>Notes sur la parcelle<textarea value={description} maxLength={600} onChange={event => setDescription(event.target.value)} rows={2} /></label>
      <button className="secondary" disabled={busy || !name.trim()} type="submit">Créer la parcelle</button>
    </form>}
    {error && <p role="alert" className="error">{error}</p>}
    <div className="plot-list">
      {plots.map(plot => <button type="button" className="plot-button" key={plot.id} aria-pressed={selected === plot.id}
        onClick={() => { if (selected !== plot.id) { setSelected(plot.id); setDetail(undefined); setChosen([]); } }}>
        <span><strong>{plot.name}</strong>{plot.location && <small>{plot.location}</small>}</span><ChevronRight size={17} aria-hidden />
      </button>)}
    </div>
    {!plots.length && !creating && <p className="muted">Créez une parcelle pour regrouper ses analyses et comparer les photos au fil du temps.</p>}
    {selected && !detail && !error && <p className="muted" role="status">Chargement de la parcelle…</p>}
    {detail && <div className="plot-content">
      <h3>{detail.plot.name}</h3>
      {detail.plot.description && <p className="preline">{detail.plot.description}</p>}
      {scans.length === 0 ? <p className="muted">Choisissez cette parcelle lors d’une analyse, ou rattachez une analyse depuis l’historique.</p> : <>
        <div className="plot-grid">
          <div>
            <h4>Dernières observations</h4>
            <p className="muted">Cochez deux observations pour les comparer.</p>
            <ul className="plot-scans">
              {scans.map(item => <li key={item.diagnosis.id}>
                <input type="checkbox" aria-label={`Comparer ${item.diagnosis.filename} du ${dateText(item.diagnosis.created_at)}`}
                  checked={chosen.includes(item.diagnosis.id)}
                  disabled={chosen.length >= 2 && !chosen.includes(item.diagnosis.id)}
                  onChange={event => setChosen(ids => event.target.checked ? [...ids, item.diagnosis.id] : ids.filter(id => id !== item.diagnosis.id))} />
                <button type="button" className="scan-link" onClick={() => onOpen(item.diagnosis.id)}>
                  <strong>{item.diagnosis.label}</strong><small>{dateText(item.diagnosis.created_at)} · {reviewLabels[item.review.status]}</small>
                </button>
              </li>)}
            </ul>
          </div>
          <div className="chart-box">
            <h4>Prédictions par classe</h4>
            <p className="muted">Analyses entraînées au-dessus du seuil du modèle, sur les 100 dernières observations au maximum.</p>
            {counts.map(item => <div className="chart-row" key={item.label}>
              <span>{item.label}</span><strong>{item.count}</strong>
              <meter value={item.count} min={0} max={Math.max(1, ...counts.map(row => row.count))} aria-label={item.label} />
            </div>)}
          </div>
        </div>
        {comparison.length === 2 && <div className="comparison">
          <h4>Comparaison des observations</h4>
          <div className="compare-grid">{comparison.map(item => <article key={item.diagnosis.id}>
            {item.has_photo ? <img src={analysisPhoto(item.diagnosis.id)} alt={item.diagnosis.filename} /> :
              <div className="compare-placeholder"><Camera size={23} /><span>Photo indisponible</span></div>}
            <p className="muted">{dateText(item.diagnosis.created_at)}</p>
            <strong>{item.diagnosis.label}</strong>
            <p className="muted">{reviewLabels[item.review.status]}</p>
            {item.review.note && <p className="preline">{item.review.note}</p>}
          </article>)}</div>
        </div>}
      </>}
    </div>}
  </section>;
}

export function AnalysisDialog({ id, plots, activeModel, onClose, onSaved }: {
  id: string; plots: Plot[]; activeModel?: Model; onClose: () => void; onSaved: (item: AnalysisDetail) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const urlRef = useRef("");
  const alive = useRef(true);
  const [detail, setDetail] = useState<AnalysisDetail>();
  const [plot, setPlot] = useState("");
  const [note, setNote] = useState("");
  const [status, setStatus] = useState<ReviewStatus>("pending");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [explanationUrl, setExplanationUrl] = useState("");

  useEffect(() => {
    alive.current = true;
    const element = dialog.current;
    element?.showModal();
    getAnalysis(id).then(item => {
      if (!alive.current) return;
      setDetail(item);
      setPlot(item.diagnosis.plot || "");
      setNote(item.review.note);
      setStatus(item.review.status);
    }).catch(cause => { if (alive.current) setError(cause.message); });
    return () => {
      alive.current = false;
      element?.close();
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    };
  }, [id]);

  async function save(event: React.FormEvent) {
    event.preventDefault();
    setSaving(true);
    setNotice("");
    setError("");
    try {
      const item = await saveReview(id, { plot: plot || null, note, status });
      setDetail(item);
      onSaved(item);
      setNotice("Suivi enregistré.");
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setSaving(false);
    }
  }

  async function explain() {
    setExplaining(true);
    setError("");
    try {
      const blob = await loadExplanation(id);
      if (!alive.current) return;
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
      urlRef.current = URL.createObjectURL(blob);
      setExplanationUrl(urlRef.current);
    } catch (cause) {
      if (alive.current) setError((cause as Error).message);
    } finally {
      if (alive.current) setExplaining(false);
    }
  }

  const result = detail?.diagnosis;
  const canExplain = result?.model.mode === "trained" && result.model.version === activeModel?.version && detail?.has_photo;
  return <dialog className="analysis-dialog" ref={dialog} onCancel={onClose} aria-labelledby="analysis-detail-title">
    <div className="section-heading">
      <h2 id="analysis-detail-title">Fiche d’analyse</h2>
      <button type="button" className="secondary" onClick={onClose} aria-label="Fermer"><X size={19} /></button>
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    {result && detail ? <>
      <div className="analysis-summary">
        <div>
          <p className="muted">{dateText(result.created_at)} · {result.filename}</p>
          <h3>{result.label}</h3>
          <p className="muted">{result.model.mode === "demo" ? "Simulation" : result.uncertain ? "Analyse incertaine" : "Prédiction"}
            {result.confidence !== null && ` · ${scoreText(result.confidence)}`}</p>
        </div>
        <a className="secondary" href={analysisReport(id)} download><FileDown size={16} aria-hidden /> Télécharger le PDF</a>
      </div>
      {detail.has_photo && <div className="compare-grid detail-media">
        <figure><img src={analysisPhoto(id)} alt={result.filename} /><figcaption>Photo analysée</figcaption></figure>
        {explanationUrl && <figure>
          <img src={explanationUrl} alt="Carte de sensibilité par masquage" />
          <figcaption>Zones où le masquage réduit le score du modèle. L’orange indique une baisse plus forte.</figcaption>
        </figure>}
      </div>}
      {canExplain && !explanationUrl && <button type="button" className="secondary" onClick={() => void explain()} disabled={explaining}>
        <ScanSearch size={16} aria-hidden /> {explaining ? "Calcul en cours…" : "Expliquer la prédiction"}
      </button>}
      <form className="edit-box" onSubmit={save}>
        <div className="form-columns">
          <label>Parcelle<input list="review-plots" value={plot} maxLength={100} onChange={event => setPlot(event.target.value)} />
            <datalist id="review-plots">{plots.map(item => <option key={item.id} value={item.name} />)}</datalist></label>
          <label>Statut du suivi<select value={status} onChange={event => setStatus(event.target.value as ReviewStatus)}>
            {Object.entries(reviewLabels).map(([state, label]) => <option key={state} value={state}>{label}</option>)}
          </select></label>
        </div>
        <label>Notes de suivi<textarea value={note} maxLength={2000} rows={3} onChange={event => setNote(event.target.value)} /></label>
        <button type="submit" className="secondary" disabled={saving}>{saving ? "Enregistrement…" : "Enregistrer le suivi"}</button>
        {notice && <span className="saved" role="status">{notice}</span>}
      </form>
    </> : !error && <p className="muted" role="status">Chargement de l’analyse…</p>}
  </dialog>;
}

export function ModelCard({ model }: { model?: Model }) {
  const [data, setData] = useState<Evaluation | null>();
  const [comparison, setComparison] = useState<ModelBenchmark[]>([]);
  useEffect(() => {
    let active = true;
    if (model?.mode === "trained") {
      getEvaluation().then(value => { if (active) setData(value); }).catch(() => { if (active) setData(null); });
      getModelComparison().then(value => { if (active) setComparison(value); }).catch(() => { if (active) setComparison([]); });
    }
    return () => { active = false; };
  }, [model?.mode, model?.version]);
  const evaluation = model?.mode === "trained" && data?.model_version === model.version ? data : null;
  return <section className="panel work-section" id="modele">
    <div className="section-heading"><h2>Fiche modèle</h2>
      {model?.name && <span className="status">{model.name}</span>}
    </div>
    <p className="muted">Classification des feuilles de tomate sur quatre classes. L’évaluation interne utilise des feuilles PlantVillage séparées de l’entraînement.</p>
    {comparison.length > 1 && <div className="table-wrap model-comparison">
      <table><caption>Comparaison des modèles · test interne PlantVillage</caption>
        <thead><tr><th scope="col">Modèle</th><th scope="col">F1 macro · validation</th><th scope="col">F1 macro · test</th><th scope="col">Erreurs sur le test</th></tr></thead>
        <tbody>{comparison.map(row => <tr key={row.name}>
          <th scope="row">{row.name}</th>
          <td>{scoreText(row.validation_f1_macro)}</td>
          <td>{scoreText(row.test_f1_macro)}</td>
          <td>{row.test_errors} / {row.test_images.toLocaleString("fr-FR")}</td>
        </tr>)}</tbody>
      </table>
    </div>}
    {evaluation ? <>
      <div className="model-metrics">
        <div><span>F1 macro · validation</span><strong>{scoreText(evaluation.metrics.best_validation_f1_macro)}</strong></div>
        <div><span>F1 macro · test</span><strong>{scoreText(evaluation.metrics.test_f1_macro)}</strong></div>
      </div>
      <div className="plot-grid">
        <div className="chart-box">
          <h4>Rappel par classe sur le test</h4>
          {evaluation.class_ids.map(id => <div className="chart-row" key={id}>
            <span>{classLabels[id] ?? id}</span><strong>{scoreText(evaluation.metrics[`test_recall_${id}`])}</strong>
            <meter value={evaluation.metrics[`test_recall_${id}`]} min={0} max={1} aria-label={classLabels[id] ?? id} />
          </div>)}
        </div>
        <div className="table-wrap">
          <table className="matrix"><caption>Matrice de confusion · lignes réelles, colonnes prédites</caption>
            <thead><tr><th scope="col">Classe</th>{evaluation.class_ids.map(id => <th scope="col" key={id}>{classLabels[id] ?? id}</th>)}</tr></thead>
            <tbody>{evaluation.test_confusion_matrix.map((numbers, index) => <tr key={evaluation.class_ids[index]}>
              <th scope="row">{classLabels[evaluation.class_ids[index]]}</th>
              {numbers.map((value, column) => <td className={column === index ? "matrix-match" : ""} key={column}>{value}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      </div>
    </> : <p className="muted">Rapport d’évaluation indisponible pour cette version.</p>}
  </section>;
}
