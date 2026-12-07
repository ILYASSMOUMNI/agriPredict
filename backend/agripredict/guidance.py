"""Plan d'action agronomique structuré par classe de feuille de tomate."""

from .schemas import AgronomicAdvice

_PROTOCOLS: dict[str, AgronomicAdvice] = {
    "healthy": AgronomicAdvice(
        class_id="healthy",
        urgency="low",
        urgency_label="Préventif",
        summary="Aucun signe foliaire de maladie détecté sur cette capture. Maintenez la surveillance régulière.",
        symptoms_to_confirm=[
            "Feuillage vert uniforme sans taches brunes ni auréoles jaunes.",
            "Face inférieure des feuilles propre, sans duvet olive ou grisâtre.",
        ],
        immediate_actions=[
            "Poursuivre le contrôle visuel hebdomadaire (en particulier sur les feuilles basses).",
            "Maintenir une bonne aération de la serre pour éviter la condensation matinale.",
        ],
        biological_treatments=[
            "Aucun traitement curatif nécessaire.",
            "En prévention par temps humide : décoction de prêle ou renforcement par biostimulants.",
        ],
        prevention=[
            "Arroser au pied (goutte-à-goutte) plutôt que par aspersion sur le feuillage.",
            "Respecter l'espacement entre plants et retirer les gourmands pour limiter l'humidité.",
        ],
    ),
    "early_blight": AgronomicAdvice(
        class_id="early_blight",
        urgency="medium",
        urgency_label="Modérée · Agir sous 48 h",
        summary="Alternariose (Alternaria solani) suspectée : maladie fongique progressant des feuilles basses vers le haut.",
        symptoms_to_confirm=[
            "Taches brun foncé à noires avec anneaux concentriques caractéristiques (« en cible »).",
            "Jaunissement (halo chlorotique) autour des lésions, débutant souvent sur les feuilles âgées.",
        ],
        immediate_actions=[
            "Retirer délicatement et évacuer hors de la parcelle les feuilles atteintes (ne pas composter).",
            "Désinfecter les sécateurs entre chaque plant et éviter de manipuler le feuillage humide.",
            "Stopper immédiatement tout arrosage sur les feuilles.",
        ],
        biological_treatments=[
            "Application préventive/stoppante de fongicide cuprique autorisé (bouillie bordelaise à dose homologuée).",
            "Biofongicides à base de Bacillus subtilis ou bicarbonate de potassium en début d'attaque.",
        ],
        prevention=[
            "Pailler le sol pour bloquer les projections de spores lors de l'arrosage ou de la pluie.",
            "Assurer une fertilisation équilibrée (éviter les carences azotées qui fragilisent les plants).",
        ],
    ),
    "late_blight": AgronomicAdvice(
        class_id="late_blight",
        urgency="high",
        urgency_label="Critique · Action immédiate",
        summary="Mildiou (Phytophthora infestans) suspecté : propagation très rapide par temps frais et humide pouvant détruire la parcelle.",
        symptoms_to_confirm=[
            "Plages irrégulières vert-grisâtre à brun-noir d'aspect huileux/aqueux sur le limbe.",
            "Fin duvet blanchâtre visible sous la feuille en conditions humides (tôt le matin).",
        ],
        immediate_actions=[
            "Isoler la zone touchée : retirer immédiatement les feuilles infectées (ou le plant entier si la tige est atteinte).",
            "Ventiler au maximum la serre dès le matin pour abaisser l'humidité relative sous 75 %.",
            "Inspecter les plants voisins dans un rayon de 2 à 3 mètres et enregistrer des captures de suivi.",
        ],
        biological_treatments=[
            "Intervention rapide au cuivre homologué avant tout épisode humide (respecter le délai avant récolte).",
            "Consulter un conseiller phytosanitaire local en cas d'extension rapide sur plusieurs rangs.",
        ],
        prevention=[
            "Surveiller le risque météo (humidité > 80 % et 12–24 °C) et arroser strictement le matin au pied.",
            "Éliminer tous les résidus de culture en fin de cycle et pratiquer la rotation culturale.",
        ],
    ),
    "leaf_mold": AgronomicAdvice(
        class_id="leaf_mold",
        urgency="medium",
        urgency_label="Modérée · Aération prioritaire",
        summary="Moisissure des feuilles (Passalora fulva) suspectée : fréquente en serre confinée lorsque l'humidité dépasse 85 %.",
        symptoms_to_confirm=[
            "Taches vert pâle à jaunes mal délimitées sur la face supérieure des feuilles.",
            "Feutrage velouté olive-brun à violacé sur la face inférieure correspondante.",
        ],
        immediate_actions=[
            "Ouvrir les ouvrants / activer la ventilation pour faire chuter l'hygrométrie sous 80 %.",
            "Effeuiller les feuilles basses très touchées et les placer en sac fermé pour éviter la dispersion des spores.",
            "Réduire la densité foliaire pour améliorer la circulation de l'air entre les rangs.",
        ],
        biological_treatments=[
            "Pulvérisation de bicarbonate de potassium ou soufre mouillable (hors fortes chaleurs).",
            "Biofongicides compatibles agriculture biologique si la pression reste élevée.",
        ],
        prevention=[
            "Éviter l'arrosage en fin de journée qui maintient une forte humidité nocturne sous serre.",
            "Privilégier des variétés de tomate résistantes (gène Cf) pour la campagne suivante.",
        ],
    ),
}


def advice_for(class_id: str, *, uncertain: bool = False) -> AgronomicAdvice:
    base = _PROTOCOLS.get(class_id, _PROTOCOLS["healthy"])
    if not uncertain:
        return base
    return base.model_copy(
        update={
            "urgency": "medium" if base.urgency == "high" else base.urgency,
            "urgency_label": f"Vérification recommandée ({base.urgency_label})",
            "summary": (
                f"Confiance du modèle inférieure au seuil : {base.summary} "
                "Reprenez une photo nette à la lumière naturelle et validez via la fiche expert avant traitement."
            ),
            "immediate_actions": [
                "Reprendre une photo rapprochée et bien éclairée (recto et verso de la feuille).",
                "Confirmer ou corriger la prédiction dans la fiche de suivi (Human-in-the-Loop).",
                *base.immediate_actions,
            ],
        }
    )
