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
  camera_id: string | null;
  created_at: string;
  plot: string | null;
  label: string;
  model: Model;
  read_at: string | null;
  source: "camera" | "manual";
  priority: "standard" | "high";
  diagnosis_id: string | null;
};

export type AgronomicAdvice = {
  class_id: string;
  urgency: "low" | "medium" | "high";
  urgency_label: string;
  summary: string;
  symptoms_to_confirm: string[];
  immediate_actions: string[];
  biological_treatments: string[];
  prevention: string[];
  source?: "reference" | "llm";
  llm_model?: string | null;
  context_used?: string[];
};
export type ExpertFeedback = {
  is_correct: boolean;
  true_class_id: string;
  true_label: string;
  comment: string;
  reviewed_at: string;
};
export type FeedbackStats = {
  total_reviewed: number;
  confirmed_correct: number;
  corrected_count: number;
  field_accuracy: number | null;
  ready_for_retraining: number;
};
export type DiseaseRiskScore = {
  class_id: string;
  label: string;
  score: number;
  level: "low" | "moderate" | "high";
};
export type WeatherRiskReport = {
  location: string;
  latitude: number;
  longitude: number;
  fetched_at: string;
  avg_temp_c: number;
  max_humidity_pct: number;
  rain_48h_mm: number;
  recent_plot_diseases: number;
  overall_level: "low" | "moderate" | "high";
  diseases: DiseaseRiskScore[];
  recommendation: string;
};
export type ReviewStatus = "pending" | "monitor" | "resolved";
export type Review = { status: ReviewStatus; note: string };
export type AnalysisDetail = {
  diagnosis: Diagnosis;
  review: Review;
  has_photo: boolean;
  guidance?: AgronomicAdvice | null;
  feedback?: ExpertFeedback | null;
};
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
  feedback?: FeedbackStats;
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
export const saveFeedback = (
  id: string,
  feedback: { is_correct: boolean; true_class_id?: string | null; comment?: string },
) => request<AnalysisDetail>(`diagnoses/${id}/feedback`, jsonPost(feedback));
export const generateLlmPlan = (
  id: string,
  options?: { farmer_context?: string; city?: string | null },
) => request<AnalysisDetail>(`diagnoses/${id}/plan`, {
  ...jsonPost(options ?? {}),
  signal: AbortSignal.timeout(40_000),
});
export const getGuidance = (classId: string, uncertain = false) =>
  request<AgronomicAdvice>(`guidance/${encodeURIComponent(classId)}?uncertain=${uncertain ? "true" : "false"}`);
export const feedbackExportUrl = () => resource("operations/feedback/export");
export const getPlotWeatherRisk = (plotId: string, city?: string) =>
  request<WeatherRiskReport>(
    `plots/${plotId}/weather-risk${city ? `?city=${encodeURIComponent(city)}` : ""}`,
  );
export const getWeatherRisk = (city: string) =>
  request<WeatherRiskReport>(`weather-risk?city=${encodeURIComponent(city)}`);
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
