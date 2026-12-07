export type Model = {
  mode: "demo" | "trained" | "unavailable";
  name: string | null;
  version: string | null;
};

export type Diagnosis = {
  id: string;
  created_at: string;
  filename: string;
  plot: string | null;
  class_id: string;
  label: string;
  confidence: number | null;
  uncertain: boolean;
  model: Model;
};

export type Camera = {
  id: string;
  plot: string | null;
  last_capture: string;
  label: string;
  uncertain: boolean;
  model: Model;
};

export type CameraAlert = {
  id: string;
  camera_id: string;
  created_at: string;
  plot: string | null;
  label: string;
  model: Model;
  read_at: string | null;
};

export type ReviewStatus = "pending" | "monitor" | "resolved";
export type Review = { status: ReviewStatus; note: string };
export type AnalysisDetail = { diagnosis: Diagnosis; review: Review; has_photo: boolean };
export type Plot = { id: string; name: string; location: string; description: string };
export type PlotDetail = { plot: Plot; analyses: AnalysisDetail[] };
export type Evaluation = {
  model_version: string;
  class_ids: string[];
  metrics: Record<string, number>;
  test_confusion_matrix: number[][];
};
export type ModelBenchmark = {
  name: string;
  validation_f1_macro: number;
  test_f1_macro: number;
  test_images: number;
  test_errors: number;
};
export type DriftReading = {
  status: "unavailable" | "pending" | "normal" | "alert";
  threshold: number;
  minimum_samples: number;
  distance: number | null;
  reference_count: number;
  sample_count: number;
  reference_bins: number[];
  sample_bins: number[];
};
export type DriftScenario = "control" | "dark";
export type DriftSimulation = {
  id: string;
  created_at: string;
  scenario: DriftScenario;
  reading: DriftReading;
};
export type OperationsStatus = {
  serving: Model;
  deployment: { registry_version: string; model_version: string } | null;
  release_check: {
    model_name: string;
    model_version: string;
    passed: boolean;
    examples: { expected: string; predicted: string; uncertain: boolean }[];
  } | null;
  drift: DriftReading;
  simulations: DriftSimulation[];
};

const api = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const resource = (path: string) => `${api}/api/v1/${path}`;

async function responseFor(path: string, options?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(resource(path), {
      signal: AbortSignal.timeout(20_000),
      ...options,
    });
  } catch {
    throw new Error("Impossible de joindre l’API AgriPredict.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "La requête a échoué.");
  }
  return response;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  return (await responseFor(path, options)).json();
}

const jsonPost = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getModel = () => request<Model>("model");
export const getHistory = () => request<Diagnosis[]>("diagnoses?limit=100");
export const getPlots = () => request<Plot[]>("plots");
export const createPlot = (plot: Omit<Plot, "id">) => request<Plot>("plots", jsonPost(plot));
export const getPlot = (id: string) => request<PlotDetail>(`plots/${id}`);
export const getAnalysis = (id: string) => request<AnalysisDetail>(`diagnoses/${id}`);
export const saveReview = (id: string, review: Review & { plot: string | null }) =>
  request<AnalysisDetail>(`diagnoses/${id}/review`, jsonPost(review));
export const analysisPhoto = (id: string) => resource(`diagnoses/${id}/photo`);
export const analysisReport = (id: string) => resource(`diagnoses/${id}/report`);
export const loadExplanation = async (id: string) =>
  (await responseFor(`diagnoses/${id}/explanation`, { signal: AbortSignal.timeout(60_000) })).blob();
export const getEvaluation = () => request<Evaluation | null>("model/evaluation");
export const getModelComparison = () => request<ModelBenchmark[]>("model/comparison");
export const getOperations = () => request<OperationsStatus>("operations");
export const simulateDrift = (scenario: DriftScenario) =>
  request<DriftSimulation>(`operations/drift/${scenario}`, { method: "POST" });
export const getCameras = () => request<Camera[]>("cameras");
export const getAlerts = () => request<CameraAlert[]>("alerts");
export const markAlertRead = (id: string) => request<CameraAlert>(`alerts/${id}/read`, { method: "POST" });

export function sendFrame(camera: string, photo: Blob, plot: string, capturedAt: string) {
  const body = new FormData();
  body.append("image", photo, "capture.jpg");
  body.append("plot", plot);
  body.append("captured_at", capturedAt);
  return request<{ camera: Camera; alert: CameraAlert | null }>(`cameras/${camera}/frames`, {
    method: "POST",
    body,
  });
}

export function analyze(image: File, plot: string) {
  const body = new FormData();
  body.append("image", image);
  if (plot.trim()) body.append("plot", plot.trim());
  return request<Diagnosis>("diagnoses", { method: "POST", body });
}
