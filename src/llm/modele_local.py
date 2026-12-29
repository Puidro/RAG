"""
Mode 0 : modèle LOCAL avec Ollama.

Aucune donnée ne quitte la machine pour la génération.
Si Ollama est arrêté ou le modèle absent, une ErreurLLM explicite est levée.
"""
import requests

import config
from src.llm.commun import ErreurLLM

MESSAGE_ARRETE = "Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez."


def _message_modele_absent():
    return (f"Le modèle {config.MODELE_LOCAL} n'est pas installé. "
            f"Commande : ollama pull {config.MODELE_LOCAL}")


def verifier():
    """Renvoie (ok, message) : Ollama est-il démarré et le modèle installé ?"""
    try:
        reponse = requests.get(config.URL_OLLAMA + "/api/tags", timeout=3)
        reponse.raise_for_status()
        noms = [m.get("name", "") for m in reponse.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return False, MESSAGE_ARRETE
    if not any(nom.startswith(config.MODELE_LOCAL) for nom in noms):
        return False, _message_modele_absent()
    return True, f"Ollama prêt (modèle {config.MODELE_LOCAL})."


def generer(messages):
    """Envoie les messages à Ollama et renvoie le texte généré."""
    corps = {
        "model": config.MODELE_LOCAL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": config.TEMPERATURE, "num_ctx": 2048,
                    "num_predict": config.MAX_TOKENS_REPONSE},
    }
    try:
        reponse = requests.post(config.URL_OLLAMA + "/api/chat", json=corps,
                                timeout=config.DELAI_OLLAMA_SECONDES)
    except requests.Timeout as erreur:
        raise ErreurLLM("La génération a dépassé le délai. Le modèle est peut-être "
                        "trop lent sur cette machine.") from erreur
    except requests.ConnectionError as erreur:
        raise ErreurLLM(MESSAGE_ARRETE) from erreur
    except requests.RequestException as erreur:
        raise ErreurLLM("Erreur lors de l'appel à Ollama. Réessayez.") from erreur

    if reponse.status_code == 404:
        raise ErreurLLM(_message_modele_absent())
    if reponse.status_code != 200:
        raise ErreurLLM(f"Ollama a répondu avec une erreur (code {reponse.status_code}).")
    try:
        texte = (reponse.json()["message"]["content"] or "").strip()
    except (ValueError, KeyError, TypeError) as erreur:
        raise ErreurLLM("Réponse inattendue d'Ollama.") from erreur
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte
