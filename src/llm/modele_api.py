"""
Mode 1 : modèle en ligne avec l'API Groq (offre gratuite).

- La clé est lue dans GROQ_API_KEY (variable d'environnement ou fichier .env).
  Elle n'est jamais écrite dans le code, ni affichée, ni journalisée.
- Le modèle ne reçoit que la question et les passages retrouvés par le RAG.
- Toute erreur (clé absente, quota, délai, réseau) lève une ErreurLLM claire.
"""
import os

import requests

import config
from src.llm.commun import ErreurLLM


def lire_cle_api():
    """Renvoie la clé Groq depuis l'environnement, ou une chaîne vide. Ne la journalise jamais."""
    return os.environ.get(config.VARIABLE_CLE_API, "").strip()


def verifier():
    """
    Vérifie la configuration SANS appeler l'API (pour ne pas consommer le quota gratuit).
    Renvoie (ok, message). La validité réelle de la clé n'est connue qu'au premier appel.
    """
    if not lire_cle_api():
        return False, (f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                       "(voir INSTALLATION.md).")
    return True, f"Groq configuré (modèle {config.MODELE_API}). Clé présente."


def _message_erreur_http(code, reponse):
    """Messages clairs pour les codes d'erreur de Groq. Le corps de la réponse n'est pas affiché."""
    if code == 401:
        return "Clé API refusée par Groq (invalide ou révoquée). Vérifiez GROQ_API_KEY."
    if code == 429:
        attente = reponse.headers.get("retry-after")
        precision = f" Réessayez dans environ {attente} seconde(s)." if attente else ""
        return ("Limite gratuite de Groq atteinte (requêtes ou tokens par minute ou par jour)."
                + precision + " Le quota quotidien se réinitialise chaque jour.")
    if code == 400:
        return "Groq a refusé la requête (modèle ou paramètre non supporté)."
    if code >= 500:
        return "Le service Groq est temporairement indisponible. Réessayez plus tard."
    return f"Groq a répondu avec une erreur (code {code})."


def generer(messages):
    """Envoie les messages à Groq et renvoie le texte généré."""
    cle = lire_cle_api()
    if not cle:
        raise ErreurLLM(f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                        "puis relancez l'application.")
    corps = {
        "model": config.MODELE_API,
        "messages": messages,
        "temperature": config.TEMPERATURE,
        "max_completion_tokens": config.MAX_TOKENS_REPONSE,
        "reasoning_effort": "low",
    }
    entetes = {"Authorization": f"Bearer {cle}", "Content-Type": "application/json"}
    try:
        reponse = requests.post(config.URL_GROQ, json=corps, headers=entetes,
                                timeout=config.DELAI_API_SECONDES)
    except requests.Timeout as erreur:
        raise ErreurLLM("Groq n'a pas répondu dans le délai prévu. Réessayez.") from erreur
    except requests.ConnectionError as erreur:
        raise ErreurLLM("Impossible de joindre Groq. Vérifiez la connexion internet.") from erreur
    except requests.RequestException as erreur:
        raise ErreurLLM("Erreur réseau lors de l'appel à Groq. Réessayez.") from erreur

    if reponse.status_code != 200:
        raise ErreurLLM(_message_erreur_http(reponse.status_code, reponse))
    try:
        texte = reponse.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as erreur:
        raise ErreurLLM("Réponse inattendue de Groq.") from erreur
    texte = texte.strip()
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte
