"""Calcul de l'indice de risque fongique sur 48 h via l'API météo gratuite Open-Meteo."""

from datetime import UTC, datetime
import json
import logging
import time
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from .schemas import DiseaseRiskScore, WeatherRiskReport

logger = logging.getLogger(__name__)

# Coordonnées directes des principales zones agricoles marocaines (évite un appel geocoding superflu)
MOROCCO_PRESETS: dict[str, tuple[str, float, float]] = {
    "agadir": ("Agadir (Souss-Massa)", 30.4278, -9.5981),
    "souss": ("Agadir (Souss-Massa)", 30.4278, -9.5981),
    "meknes": ("Meknès", 33.8935, -5.5473),
    "meknès": ("Meknès", 33.8935, -5.5473),
    "berkane": ("Berkane", 34.9200, -2.3200),
    "kenitra": ("Kénitra (Gharb)", 34.2610, -6.5802),
    "kénitra": ("Kénitra (Gharb)", 34.2610, -6.5802),
    "casablanca": ("Casablanca", 33.5731, -7.5898),
    "rabat": ("Rabat", 34.0209, -6.8416),
    "marrakech": ("Marrakech", 31.6295, -7.9811),
    "fes": ("Fès", 34.0181, -5.0078),
    "fès": ("Fès", 34.0181, -5.0078),
    "tanger": ("Tanger", 35.7595, -5.8340),
    "el jadida": ("El Jadida (Doukkala)", 33.2316, -8.5007),
    "larache": ("Larache (Loukkos)", 35.1932, -6.1557),
}

_CACHE: dict[str, tuple[float, WeatherRiskReport]] = {}
_CACHE_TTL_SECONDS = 900.0


def _http_get_json(url: str, timeout: float = 6.0) -> dict:
    req = urlrequest.Request(url, headers={"User-Agent": "AgriPredict/0.2"})
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_location(city: str) -> tuple[str, float, float]:
    cleaned = city.strip()
    if not cleaned:
        raise ValueError("Renseignez une ville ou un emplacement pour calculer le risque météo.")
    key = cleaned.casefold()
    for preset_key, coords in MOROCCO_PRESETS.items():
        if preset_key in key:
            return coords
    query = urlparse.urlencode({"name": cleaned, "count": 1, "language": "fr", "format": "json"})
    data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{query}")
    results = data.get("results") or []
    if not results:
        raise ValueError(f"Ville introuvable pour la météo : « {cleaned} ».")
    hit = results[0]
    label = ", ".join(p for p in (hit.get("name"), hit.get("country")) if p)
    return label or cleaned, float(hit["latitude"]), float(hit["longitude"])


def compute_disease_risks(
    avg_temp_c: float,
    max_humidity_pct: float,
    rain_48h_mm: float,
    recent_diseases: int = 0,
) -> tuple[str, list[DiseaseRiskScore], str]:
    """Modèle épidémiologique simple et transparent sur 48 h pour les 3 maladies fongiques."""
    # Mildiou : optimal 12–24 °C + humidité >= 80 % + pluie
    late_score = 0
    if 10 <= avg_temp_c <= 25:
        late_score += 35
    if max_humidity_pct >= 85:
        late_score += 45
    elif max_humidity_pct >= 75:
        late_score += 25
    if rain_48h_mm >= 2.0:
        late_score += 20
    elif rain_48h_mm > 0:
        late_score += 10

    # Moisissure des feuilles : serre humide >= 85 % et 18–26 °C
    mold_score = 0
    if 17 <= avg_temp_c <= 27:
        mold_score += 35
    if max_humidity_pct >= 85:
        mold_score += 55
    elif max_humidity_pct >= 75:
        mold_score += 30

    # Alternariose : 20–30 °C + humidité >= 70 %
    early_score = 0
    if 19 <= avg_temp_c <= 31:
        early_score += 40
    if max_humidity_pct >= 75:
        early_score += 35
    elif max_humidity_pct >= 65:
        early_score += 20
    if rain_48h_mm >= 1.0:
        early_score += 15

    boost = min(15, recent_diseases * 5)
    scores = [
        ("late_blight", "Mildiou", min(100, late_score + boost)),
        ("leaf_mold", "Moisissure des feuilles", min(100, mold_score + boost)),
        ("early_blight", "Alternariose", min(100, early_score + boost)),
    ]

    def _level(val: int) -> str:
        return "high" if val >= 70 else ("moderate" if val >= 45 else "low")

    diseases = [
        DiseaseRiskScore(class_id=cid, label=label, score=val, level=_level(val))
        for cid, label, val in sorted(scores, key=lambda item: item[2], reverse=True)
    ]
    top = diseases[0]
    overall = top.level
    if overall == "high":
        recommendation = (
            f"Risque élevé de {top.label.lower()} dans les 48 h (humidité max {round(max_humidity_pct)} %). "
            "Ventilez la serre dès le matin, évitez tout arrosage foliaire et inspectez les feuilles basses."
        )
    elif overall == "moderate":
        recommendation = (
            f"Conditions favorables à {top.label.lower()} ({round(avg_temp_c, 1)} °C, humidité max {round(max_humidity_pct)} %). "
            "Renforcez la surveillance sur la parcelle et arrosez uniquement au pied."
        )
    else:
        recommendation = (
            "Conditions météo peu favorables aux maladies fongiques sur les prochaines 48 h. "
            "Poursuivez le suivi préventif habituel."
        )
    return overall, diseases, recommendation


def fetch_weather_risk(city: str, *, recent_diseases: int = 0) -> WeatherRiskReport:
    cache_key = f"{city.strip().casefold()}:{recent_diseases}"
    now_mono = time.monotonic()
    cached = _CACHE.get(cache_key)
    if cached and now_mono - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]

    location_label, lat, lon = _resolve_location(city)
    query = urlparse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation",
            "forecast_days": 2,
            "timezone": "auto",
        }
    )
    try:
        forecast = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{query}")
    except (urlerror.URLError, TimeoutError, OSError) as exc:
        logger.warning("Open-Meteo injoignable pour %s : %s", location_label, exc)
        raise ConnectionError("Service météo Open-Meteo temporairement injoignable.") from exc

    hourly = forecast.get("hourly") or {}
    temps = [float(v) for v in (hourly.get("temperature_2m") or [])[:48] if v is not None]
    hums = [float(v) for v in (hourly.get("relative_humidity_2m") or [])[:48] if v is not None]
    rains = [float(v) for v in (hourly.get("precipitation") or [])[:48] if v is not None]
    if not temps or not hums:
        raise ValueError("Prévisions météo Open-Meteo incomplètes.")

    avg_temp = round(sum(temps) / len(temps), 1)
    max_hum = round(max(hums), 1)
    rain_total = round(sum(rains), 1)
    overall, diseases, recommendation = compute_disease_risks(
        avg_temp, max_hum, rain_total, recent_diseases=recent_diseases
    )
    report = WeatherRiskReport(
        location=location_label,
        latitude=round(lat, 4),
        longitude=round(lon, 4),
        fetched_at=datetime.now(UTC),
        avg_temp_c=avg_temp,
        max_humidity_pct=max_hum,
        rain_48h_mm=rain_total,
        recent_plot_diseases=recent_diseases,
        overall_level=overall,
        diseases=diseases,
        recommendation=recommendation,
    )
    _CACHE[cache_key] = (now_mono, report)
    return report
