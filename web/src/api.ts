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

const api = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${api}/api/v1/${path}`, options);
  } catch {
    throw new Error("Impossible de joindre l’API AgriPredict.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "La requête a échoué.");
  }
  return response.json();
}

export const getModel = () => request<Model>("model");
export const getHistory = () => request<Diagnosis[]>("diagnoses");

export function analyze(image: File, plot: string) {
  const body = new FormData();
  body.append("image", image);
  if (plot.trim()) body.append("plot", plot.trim());
  return request<Diagnosis>("diagnoses", { method: "POST", body });
}
