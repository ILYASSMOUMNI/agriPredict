import { Bell, CircleStop, Video } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getAlerts, getCameras, markAlertRead, sendFrame, type Camera, type CameraAlert, type Model } from "./api";

const dateFormat = new Intl.DateTimeFormat("fr-MA", { dateStyle: "short", timeStyle: "short" });
const sampleInterval = 15_000;

async function capture(video: HTMLVideoElement) {
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise<Blob | null>(resolve => canvas.toBlob(resolve, "image/jpeg", 0.85));
}

export function Surveillance({ model, onOpenAnalysis }: { model?: Model; onOpenAnalysis: (id: string) => void }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [alerts, setAlerts] = useState<CameraAlert[]>([]);
  const [cameraId, setCameraId] = useState("webcam");
  const [plot, setPlot] = useState("");
  const [stream, setStream] = useState<MediaStream>();
  const [starting, setStarting] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [alertError, setAlertError] = useState("");
  const [permission, setPermission] = useState(typeof Notification === "undefined" ? "unsupported" : Notification.permission);
  const video = useRef<HTMLVideoElement>(null);
  const mounted = useRef(true);
  const notified = useRef<Set<string> | null>(null);
  const acknowledged = useRef(new Map<string, CameraAlert>());

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function sync() {
      try {
        const [cameraList, alertList] = await Promise.all([getCameras(), getAlerts()]);
        if (!active) return;
        setCameras(cameraList);
        setAlerts(alertList.map(alert => alert.read_at ? alert : acknowledged.current.get(alert.id) ?? alert));
        acknowledged.current = new Map(
          [...acknowledged.current].filter(([id]) => alertList.some(alert => alert.id === id && !alert.read_at)),
        );
        setAlertError("");
        if (notified.current !== null && permission === "granted" && typeof Notification !== "undefined") {
          for (const alert of alertList.filter(alert => !alert.read_at && !notified.current!.has(alert.id))) {
            try {
              const title = alert.model.mode === "demo" ? "Simulation" : alert.priority === "high" ? "Alerte prioritaire" : "Alerte caméra";
              const notification = new Notification(`AgriPredict · ${title}`, {
                body: `${alert.label} · ${alert.plot || alert.camera_id || "Analyse manuelle"}`,
                tag: alert.id,
              });
              notification.onclick = () => {
                window.focus();
                window.location.hash = "surveillance";
                notification.close();
              };
            } catch {
              // The alert remains available in the inbox when the browser cannot display a system notification.
            }
          }
        }
        notified.current = new Set(alertList.map(alert => alert.id));
      } catch (cause) {
        if (active) setAlertError((cause as Error).message);
      } finally {
        if (active) timer = setTimeout(sync, 5_000);
      }
    }
    void sync();
    return () => { active = false; clearTimeout(timer); };
  }, [permission]);

  useEffect(() => {
    const player = video.current;
    if (!stream || !player) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function sample() {
      try {
        if (!player || !player.videoWidth || player.readyState < 2) return;
        const capturedAt = new Date().toISOString();
        const photo = await capture(player);
        if (!photo || !active) return;
        await sendFrame(cameraId, photo, plot, capturedAt);
        if (active) setCameraError("");
      } catch (cause) {
        if (active) setCameraError((cause as Error).message);
      } finally {
        if (active) timer = setTimeout(sample, sampleInterval);
      }
    }
    const firstCapture = () => { void sample(); };
    player.addEventListener("loadeddata", firstCapture, { once: true });
    const interrupted = () => {
      setCameraError("La webcam a été déconnectée.");
      setStream(undefined);
    };
    stream.getVideoTracks().forEach(track => track.addEventListener("ended", interrupted));
    player.srcObject = stream;
    return () => {
      active = false;
      clearTimeout(timer);
      player.removeEventListener("loadeddata", firstCapture);
      stream.getTracks().forEach(track => {
        track.removeEventListener("ended", interrupted);
        track.stop();
      });
      player.srcObject = null;
    };
  }, [stream, cameraId, plot]);

  async function start(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("La webcam nécessite localhost ou une page HTTPS.");
      return;
    }
    setStarting(true);
    setCameraError("");
    try {
      const camera = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (mounted.current) setStream(camera);
      else camera.getTracks().forEach(track => track.stop());
    } catch {
      if (mounted.current) setCameraError("Impossible d’ouvrir la webcam. Vérifiez le branchement et l’autorisation du navigateur.");
    } finally {
      if (mounted.current) setStarting(false);
    }
  }

  async function markRead(alert: CameraAlert) {
    try {
      const updated = await markAlertRead(alert.id);
      acknowledged.current.set(alert.id, updated);
      setAlerts(current => current.map(item => item.id === updated.id ? updated : item));
      setAlertError("");
    } catch (cause) {
      setAlertError((cause as Error).message);
    }
  }

  return (
    <section className="panel surveillance" id="surveillance" aria-labelledby="surveillance-title">
      <h2 id="surveillance-title">Surveillance des parcelles</h2>
      <div className="surveillance-grid">
        <div>
          <h3>Caméras</h3>
          <form className="webcam-form" onSubmit={start}>
            <label htmlFor="camera-id">Identifiant caméra</label>
            <input id="camera-id" maxLength={64} pattern="[a-zA-Z0-9_\-]{1,64}" required value={cameraId} disabled={starting || !!stream}
              onChange={event => setCameraId(event.target.value)} />
            <label htmlFor="camera-plot">Parcelle surveillée</label>
            <input id="camera-plot" required maxLength={100} placeholder="Ex. Serre 2" value={plot} disabled={starting || !!stream}
              onChange={event => setPlot(event.target.value)} />
            {stream ? <>
              <video ref={video} autoPlay muted playsInline aria-label="Aperçu de la webcam" />
              <button type="button" className="secondary" onClick={() => setStream(undefined)}><CircleStop size={16} /> Arrêter la webcam</button>
            </> : <button className="secondary" type="submit" disabled={starting || model?.mode === "unavailable" || !plot.trim()}>
              <Video size={16} /> {starting ? "Connexion…" : "Connecter la webcam"}
            </button>}
            {cameraError && <p className="error" role="alert">{cameraError}</p>}
            {stream && <p className="muted">Une capture toutes les 15 secondes. Gardez cet onglet ouvert.</p>}
          </form>
          {cameras.length > 0 && <ul className="capture-list">
            {cameras.map(camera => <li key={camera.id}>
              <strong>{camera.plot || camera.id}</strong>
              <span>{camera.id} · {dateFormat.format(new Date(camera.last_capture))}</span>
              <span>{camera.model.mode === "demo" && "Simulation · "}{camera.label}</span>
            </li>)}
          </ul>}
        </div>
        <div>
          <h3>Alertes <span className="unread">{alerts.filter(alert => !alert.read_at).length} non lue(s)</span></h3>
          {permission === "default" && <button type="button" className="secondary"
            onClick={() => { void Notification.requestPermission().then(setPermission).catch(() => setPermission("unsupported")); }}>
            <Bell size={16} /> Activer les notifications Windows
          </button>}
          {alertError && <p className="error" role="alert">{alertError}</p>}
          {alerts.length === 0 ? <p className="muted">Les alertes signalent les analyses prioritaires et les suspicions détectées par les caméras.</p>
            : <ul className="capture-list" aria-live="polite">
              {alerts.map(alert => <li key={alert.id}>
                <strong>{alert.model.mode === "demo" ? "Simulation · " : alert.priority === "high" ? "Prioritaire · " : "Suspicion · "}{alert.label}</strong>
                <span>{alert.plot || alert.camera_id || "Analyse manuelle"} · {dateFormat.format(new Date(alert.created_at))}</span>
                {alert.diagnosis_id && <button type="button" className="text-button" onClick={() => {
                  if (alert.diagnosis_id) onOpenAnalysis(alert.diagnosis_id);
                }}>Ouvrir la fiche</button>}
                {!alert.read_at && <button type="button" className="text-button" onClick={() => void markRead(alert)}>Marquer comme lue</button>}
              </li>)}
            </ul>}
        </div>
      </div>
    </section>
  );
}
