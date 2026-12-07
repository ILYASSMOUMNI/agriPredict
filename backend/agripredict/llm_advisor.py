"""Conseiller agronomique hybride LLM (Gemini API + grounding agronomique + fallback).

Génère un plan d'action personnalisé en français en combinant :
- Le diagnostic ConvNeXt-Base (classe, score de confiance, statut incertain)
- Le contexte de la parcelle (emplacement, notes, historique récent / récidives)
- La météo réelle sur 48 h (Open-Meteo) lorsque disponible
- Les remarques terrain de l'agriculteur (culture bio, délai avant récolte, etc.)
- Le protocole agronomique de référence validé (guidance.py) comme garde-fou anti-hallucination
"""

from datetime import UTC, datetime
import json
import logging
import os
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from sqlalchemy import Column, String, Table, Text, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .followup import FollowUp
from .guidance import advice_for
from .schemas import AgronomicAdvice, AnalysisDetail, WeatherRiskReport
from .storage import History
from .weather import fetch_weather_risk

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "urgency": {"type": "STRING", "enum": ["low", "medium", "high"]},
        "urgency_label": {"type": "STRING"},
        "summary": {"type": "STRING"},
        "symptoms_to_confirm": {"type": "ARRAY", "items": {"type": "STRING"}},
        "immediate_actions": {"type": "ARRAY", "items": {"type": "STRING"}},
        "biological_treatments": {"type": "ARRAY", "items": {"type": "STRING"}},
        "prevention": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "urgency",
        "urgency_label",
        "summary",
        "symptoms_to_confirm",
        "immediate_actions",
        "biological_treatments",
        "prevention",
    ],
}


def _gemini_api_key() -> str | None:
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("AGRIPREDICT_GEMINI_API_KEY") or "").strip()
    return key or None


def _gemini_model() -> str:
    return (os.getenv("AGRIPREDICT_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


def _build_grounded_prompt(
    detail: AnalysisDetail,
    reference: AgronomicAdvice,
    *,
    plot_location: str = "",
    plot_description: str = "",
    recent_plot_summary: str = "",
    weather: WeatherRiskReport | None = None,
    farmer_context: str = "",
) -> str:
    diag = detail.diagnosis
    conf_text = f"{diag.confidence * 100:.1f} %" if diag.confidence is not None else "non disponible (simulation)"
    weather_block = (
        f"- Localisation : {weather.location}\n"
        f"- Température moyenne 48 h : {weather.avg_temp_c} °C\n"
        f"- Humidité maximale 48 h : {weather.max_humidity_pct} %\n"
        f"- Pluie cumulée 48 h : {weather.rain_48h_mm} mm\n"
        f"- Niveau de risque fongique météo : {weather.overall_level}\n"
        f"- Conseil météo : {weather.recommendation}"
        if weather
        else "Non disponible."
    )
    return (
        "Tu es un ingénieur agronome expert en culture de tomates (serre et plein champ, contexte Maroc/Méditerranée).\n"
        "Rédige un plan d'action PERSONNALISÉ, CONCRET, CONCIS et FIDÈLE en français, au format JSON strict.\n\n"
        "RÈGLES DE SÉCURITÉ OBLIGATOIRES :\n"
        "1. Appuie-toi sur le protocole agronomique de référence fourni ci-dessous comme source de vérité.\n"
        "2. N'invente JAMAIS de dosage chimique précis ni de molécule phytosanitaire non homologuée.\n"
        "3. Si l'analyse est incertaine (`uncertain=True`), priorise la reprise de photo nette et la validation humaine avant tout traitement.\n"
        "4. Adapte tes recommandations à la météo 48 h, à l'historique de la parcelle (ex. récidive) et au contexte terrain de l'agriculteur.\n"
        "5. Chaque liste doit contenir 2 à 4 points courts, directement actionnables.\n\n"
        f"DIAGNOSTIC IA :\n"
        f"- Classe prédite : {diag.label} ({diag.class_id})\n"
        f"- Confiance : {conf_text}\n"
        f"- Analyse incertaine : {'OUI' if diag.uncertain else 'NON'}\n"
        f"- Modèle : {diag.model.name} ({diag.model.mode})\n\n"
        f"PARCELLE & HISTORIQUE :\n"
        f"- Parcelle : {diag.plot or 'Non renseignée'}\n"
        f"- Emplacement : {plot_location or 'Non renseigné'}\n"
        f"- Description parcelle : {plot_description or 'Aucune'}\n"
        f"- Historique récent parcelle : {recent_plot_summary or 'Première observation enregistrée'}\n"
        f"- Notes de suivi : {detail.review.note or 'Aucune'}\n"
        f"- Contexte supplémentaire de l'agriculteur : {farmer_context or 'Aucun'}\n\n"
        f"MÉTÉO RÉELLE 48 H (OPEN-METEO) :\n{weather_block}\n\n"
        f"PROTOCOLE AGRONOMIQUE DE RÉFÉRENCE (SOURCE DE VÉRITÉ) :\n"
        f"{reference.model_dump_json(indent=2)}\n"
    )


def call_gemini_json(prompt: str, *, api_key: str, model: str, timeout: float = 25.0) -> dict:
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urlparse.quote(model, safe='')}:generateContent?key={urlparse.quote(api_key, safe='')}"
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
            "responseSchema": _RESPONSE_SCHEMA,
        },
    }
    req = urlrequest.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "AgriPredict/0.2"},
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        logger.warning("Erreur API Gemini HTTP %s : %s", exc.code, detail)
        raise ConnectionError(f"API Gemini indisponible (HTTP {exc.code}).") from exc
    except (urlerror.URLError, TimeoutError, OSError) as exc:
        logger.warning("API Gemini injoignable : %s", exc)
        raise ConnectionError("Impossible de joindre l’API Gemini.") from exc

    candidates = payload.get("candidates") or []
    if not candidates:
        raise ValueError("Réponse Gemini vide.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("Contenu JSON Gemini manquant.")
    return json.loads(text)


class AgronomicAdvisor:
    """Gère la génération Gemini contextualisée et la persistance en base par analyse."""

    def __init__(self, history: History):
        self.engine = history.engine
        self.table = Table(
            "analysis_advice",
            history.metadata,
            Column("id", String(36), primary_key=True),
            Column("updated_at", String(40), nullable=False),
            Column("payload", Text, nullable=False),
        )

    def get_saved(self, analysis_id: str) -> AgronomicAdvice | None:
        with self.engine.connect() as connection:
            payload = connection.scalar(
                select(self.table.c.payload).where(self.table.c.id == analysis_id)
            )
        if not payload:
            return None
        try:
            return AgronomicAdvice.model_validate_json(payload)
        except ValueError:
            return None

    def save(self, analysis_id: str, advice: AgronomicAdvice) -> None:
        values = {
            "updated_at": datetime.now(UTC).isoformat(),
            "payload": advice.model_dump_json(),
        }
        upsert = sqlite_insert if self.engine.dialect.name == "sqlite" else postgres_insert
        with self.engine.begin() as connection:
            connection.execute(
                upsert(self.table)
                .values(id=analysis_id, **values)
                .on_conflict_do_update(index_elements=["id"], set_=values)
            )

    def generate_personalized(
        self,
        followup: FollowUp,
        detail: AnalysisDetail,
        *,
        farmer_context: str = "",
        city: str | None = None,
    ) -> AgronomicAdvice:
        diag = detail.diagnosis
        reference = advice_for(diag.class_id, uncertain=diag.uncertain)
        api_key = _gemini_api_key()
        if not api_key:
            raise RuntimeError(
                "Clé API Gemini manquante : renseignez GEMINI_API_KEY dans votre fichier .env ou votre terminal."
            )

        plot_location = ""
        plot_description = ""
        recent_summary = ""
        recent_diseases = 0
        context_tags = [
            f"{diag.model.name or 'Modèle'} ({round(diag.confidence * 100)} %)"
            if diag.confidence is not None
            else f"{diag.model.name or 'Simulation'}",
        ]

        if diag.plot:
            matching_plot = next(
                (p for p in followup.list_plots() if p.name.casefold() == diag.plot.casefold()),
                None,
            )
            if matching_plot:
                plot_location = matching_plot.location
                plot_description = matching_plot.description
                plot_detail = followup.plot_detail(matching_plot.id)
                if plot_detail and plot_detail.analyses:
                    total = len(plot_detail.analyses)
                    same_disease = sum(
                        1 for a in plot_detail.analyses if a.diagnosis.class_id == diag.class_id
                    )
                    recent_diseases = sum(
                        1
                        for a in plot_detail.analyses[:15]
                        if a.diagnosis.class_id != "healthy" and not a.diagnosis.uncertain
                    )
                    recent_summary = (
                        f"{total} analyse(s) sur la parcelle « {matching_plot.name} », "
                        f"dont {same_disease} avec la même classe ({diag.label})."
                    )
                    context_tags.append(f"Historique {matching_plot.name} ({total} analyses)")

        target_city = (city or plot_location or "").strip()
        weather: WeatherRiskReport | None = None
        if target_city:
            try:
                weather = fetch_weather_risk(target_city, recent_diseases=recent_diseases)
                context_tags.append(
                    f"Météo {weather.location} 48h ({weather.avg_temp_c} °C · {round(weather.max_humidity_pct)} % hum.)"
                )
            except Exception as exc:
                logger.info("Météo non disponible pour personnalisation LLM (%s) : %s", target_city, exc)

        if detail.review.note.strip():
            context_tags.append("Notes de suivi")
        if farmer_context.strip():
            context_tags.append("Contexte terrain agriculteur")
        context_tags.append("Protocole agronomique validé")

        model_name = _gemini_model()
        prompt = _build_grounded_prompt(
            detail,
            reference,
            plot_location=plot_location,
            plot_description=plot_description,
            recent_plot_summary=recent_summary,
            weather=weather,
            farmer_context=farmer_context.strip(),
        )
        raw = call_gemini_json(prompt, api_key=api_key, model=model_name)

        personalized = AgronomicAdvice(
            class_id=diag.class_id,
            urgency=raw["urgency"],
            urgency_label=raw["urgency_label"],
            summary=raw["summary"],
            symptoms_to_confirm=list(raw["symptoms_to_confirm"])[:5],
            immediate_actions=list(raw["immediate_actions"])[:5],
            biological_treatments=list(raw["biological_treatments"])[:5],
            prevention=list(raw["prevention"])[:5],
            source="llm",
            llm_model=model_name,
            context_used=context_tags,
        )
        self.save(diag.id, personalized)
        return personalized
