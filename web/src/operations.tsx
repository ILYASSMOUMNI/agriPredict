import { Activity, Check, Download, FlaskConical, Layers, TriangleAlert, UserCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { feedbackExportUrl, getOperations, simulateDrift, type DriftReading, type DriftScenario, type OperationsStatus } from "./api";
import { dateText } from "./followup";

const decimal = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 0 });

function Distribution({ data }: { data: DriftReading }) {
  const fractions = data.reference_bins.map((count, index) => ({
    reference: count / data.reference_count,
    observed: data.sample_count ? data.sample_bins[index] / data.sample_count : 0,
  }));
  const peak = Math.max(0.01, ...fractions.flatMap(bin => [bin.reference, bin.observed]));
  return <figure className="drift-chart">
    <figcaption>Luminosité moyenne par photo</figcaption>
    <div className="drift-legend"><span><i /> Référence</span><span><i /> Lot observé</span></div>
    <div className="drift-columns" role="img" aria-label={fractions.map((bin, index) =>
      `Intervalle ${index + 1}. Référence ${percent.format(bin.reference)}, lot observé ${percent.format(bin.observed)}`).join(". ")}>
      {fractions.map((bin, index) => <div className="drift-column" key={index}>
        <div className="drift-bars">
          <span style={{ height: `${bin.reference / peak * 100}%` }} />
          <span style={{ height: `${bin.observed / peak * 100}%` }} />
        </div>
        <small>{percent.format(index / fractions.length)}</small>
      </div>)}
    </div>
    <p className="muted">Début de chaque intervalle, de 0 % à 100 % de luminosité.</p>
  </figure>;
}

export function Operations() {
  const [data, setData] = useState<OperationsStatus>();
  const [showSimulation, setShowSimulation] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [actionError, setActionError] = useState("");

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function sync() {
      try {
        const result = await getOperations();
        if (active) {
          setData(result);
          setError("");
        }
      } catch (cause) {
        if (active) setError((cause as Error).message);
      } finally {
        if (active) timer = setTimeout(sync, 12_000);
      }
    }
    void sync();
    return () => { active = false; clearTimeout(timer); };
  }, []);

  async function run(scenario: DriftScenario) {
    setBusy(true);
    setActionError("");
    try {
      const simulation = await simulateDrift(scenario);
      setData(previous => previous && {
        ...previous, simulations: [simulation, ...previous.simulations.filter(item => item.id !== simulation.id)].slice(0, 10),
      });
      setShowSimulation(true);
    } catch (cause) {
      setActionError((cause as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const currentSimulation = showSimulation ? data?.simulations[0] : undefined;
  const reading = currentSimulation?.reading ?? data?.drift;
  const status = !reading ? "" : {
    unavailable: "Référence à préparer",
    pending: "Collecte en cours",
    normal: "Distribution stable",
    alert: "Dérive détectée",
  }[reading.status];
  const deployment = data?.deployment;
  const deployed = deployment && deployment.model_version === data?.serving.version;
  const checks = data?.release_check;

  return <section className="panel work-section" id="mlops" aria-labelledby="mlops-title">
    <div className="section-heading"><h2 id="mlops-title">Opérations MLOps</h2></div>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="ops-grid">
      <article className="ops-card">
        <Check size={19} aria-hidden />
        <h3>Contrôle DVC</h3>
        <strong>{checks ? `${checks.examples.filter(item => item.predicted === item.expected && !item.uncertain).length} / ${checks.examples.length} photos réussies` : "Contrôle à exécuter"}</strong>
        <p className="muted">Vérification de l’export ONNX et d’un exemple par classe.</p>
      </article>
      <article className="ops-card">
        <Layers size={19} aria-hidden />
        <h3>Registre MLflow</h3>
        <strong>{deployment ? `champion · version ${deployment.registry_version}` : "Alias champion à définir"}</strong>
        {data?.serving.name && <p className="muted">API · {data.serving.name} · {data.serving.version?.slice(0, 8)}</p>}
        {deployment && !deployed && <p className="error">La version promue est en attente de chargement.</p>}
      </article>
      <article className="ops-card">
        <Activity size={19} aria-hidden />
        <h3>Dérive des images</h3>
        <strong>{data?.drift.sample_count ?? 0} captures réelles observées</strong>
        <p className="muted">Jusqu’aux 100 dernières captures de la version active sur 7 jours.</p>
      </article>
      <article className="ops-card">
        <UserCheck size={19} aria-hidden />
        <h3>Human-in-the-Loop</h3>
        <strong>
          {data?.feedback?.total_reviewed
            ? `${data.feedback.total_reviewed} validée(s) · ${data.feedback.field_accuracy !== null ? percent.format(data.feedback.field_accuracy) : "—"} accord`
            : "Aucune validation expert"}
        </strong>
        <p className="muted">
          {data?.feedback?.corrected_count ?? 0} correction(s) · {data?.feedback?.ready_for_retraining ?? 0} photo(s) prête(s) pour réentraînement.
        </p>
        {Boolean(data?.feedback?.total_reviewed) && (
          <a className="secondary ops-export" href={feedbackExportUrl()} download>
            <Download size={15} aria-hidden /> Exporter dataset ZIP
          </a>
        )}
      </article>
    </div>

    <div className="ops-body">
      <div>
        <div className="section-heading"><h3>{currentSimulation ? "Résultat de la simulation" : "Surveillance en direct"}</h3>
          {currentSimulation && <button type="button" className="text-button" onClick={() => setShowSimulation(false)}>Voir les captures réelles</button>}
        </div>
        {reading && <div className={`drift-status ${reading.status}`} role={reading.status === "alert" ? "alert" : "status"}>
          {reading.status === "alert" && <TriangleAlert size={18} aria-hidden />}
          <strong>{status}</strong>
          {reading.distance !== null && <span>Distance {decimal.format(reading.distance)} · seuil {decimal.format(reading.threshold)}</span>}
        </div>}
        {reading?.status === "pending" && <p className="muted">Au moins {reading.minimum_samples} captures sont nécessaires pour évaluer la dérive.</p>}
        {reading && reading.reference_count > 0 && <Distribution data={reading} />}
      </div>
      <div>
        <h3>Tester une alerte</h3>
        <p className="muted">Le lot témoin reprend la distribution de référence. La simulation réduit la luminosité de ce même lot.</p>
        <div className="ops-actions">
          <button type="button" className="secondary" disabled={busy || !data?.drift.reference_count} onClick={() => void run("control")}>Lot témoin</button>
          <button type="button" className="secondary" disabled={busy || !data?.drift.reference_count} onClick={() => void run("dark")}>
            <FlaskConical size={16} aria-hidden /> Simuler des photos sombres
          </button>
        </div>
        {actionError && <p className="error" role="alert">{actionError}</p>}
        {Boolean(data?.simulations.length) && <div className="ops-events">
          <h4>Journal des simulations</h4>
          {data?.simulations.slice(0, 4).map(item => <p key={item.id}>
            <strong>{item.scenario === "dark" ? "Luminosité réduite" : "Lot témoin"}</strong>
            <span>{dateText(item.created_at)} · {item.reading.status === "alert" ? "Alerte déclenchée" : "Stable"}</span>
          </p>)}
        </div>}
      </div>
    </div>
    {reading?.status === "alert" && <div className="ops-response">
      <h3>Procédure de réentraînement</h3>
      <ol>
        <li>Vérifier l’éclairage et l’orientation de la caméra. Examiner quelques captures correspondantes.</li>
        <li>Faire annoter un lot représentatif et le versionner. Conserver un jeu de terrain pour le test.</li>
        <li>Entraîner un candidat dans Colab, comparer le F1 macro et le rappel par classe dans MLflow, puis valider son export avec DVC avant promotion.</li>
      </ol>
    </div>}
  </section>;
}
