"""
Comparaison du temps de réponse : mode 0 (local, Ollama) contre mode 1 (API, Groq).

Les mêmes questions et les mêmes passages sont envoyés aux deux modèles.
Prérequis : index créé, Ollama lancé avec le modèle installé, clé GROQ_API_KEY définie.

Usage (depuis le dossier du projet) :
    python scripts/comparer_llm.py
"""
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import llm, rag  # noqa: E402

FICHIER_CSV = config.RACINE / "resultats_comparaison_llm.csv"
PAUSE_API_SECONDES = 7        # reste sous la limite gratuite de Groq par minute

QUESTIONS = [
    "Quelles compétences sont développées en filière Développement Mobile ?",
    "Quels sont les débouchés de la filière Intelligence Artificielle ?",
    "Quelles sont les filières du pôle Design ?",
    "Quels modules compose le programme de Développement Fullstack ?",
    "Quelles compétences sont enseignées en Réseaux et Systèmes ?",
    "Que forme le pôle Infrastructure Digitale ?",
    "Que fait un Data Analyst ?",
    "Quels langages de programmation sont enseignés en intelligence artificielle ?",
    "Que forme la filière Design Graphique ?",
    "Quels métiers peut-on exercer après une formation en développement mobile ?",
]


def mesurer(question, passages, mode):
    """Renvoie (durée en secondes ou None, réponse ou message d'erreur)."""
    debut = time.perf_counter()
    try:
        texte = llm.generer_reponse(question, passages, mode)
    except llm.ErreurLLM as erreur:
        return None, f"ERREUR : {erreur}"
    return time.perf_counter() - debut, texte


def main():
    lignes, durees = [], {mode: [] for mode in config.NOMS_MODES}
    for numero, question in enumerate(QUESTIONS, start=1):
        passages = rag.rechercher(question)
        for mode, nom in config.NOMS_MODES.items():
            duree, texte = mesurer(question, passages, mode)
            if duree is not None:
                durees[mode].append(duree)
            lignes.append([question, nom, "" if duree is None else round(duree, 3), texte])
            print(f"[{numero}/{len(QUESTIONS)}] {nom} : "
                  + (texte if duree is None else f"{duree:.2f} s"))
        time.sleep(PAUSE_API_SECONDES)

    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as fichier:
        ecrivain = csv.writer(fichier, delimiter=";")
        ecrivain.writerow(["question", "modele", "duree_s", "reponse"])
        ecrivain.writerows(lignes)

    for mode, valeurs in durees.items():
        if valeurs:
            print(f"{config.NOMS_MODES[mode]} : moyenne {statistics.mean(valeurs):.2f} s, "
                  f"médiane {statistics.median(valeurs):.2f} s, min {min(valeurs):.2f} s, "
                  f"max {max(valeurs):.2f} s ({len(valeurs)} réponses)")
    print(f"Détail enregistré dans {FICHIER_CSV.name}")


if __name__ == "__main__":
    main()
