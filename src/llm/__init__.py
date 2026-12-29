"""
Point d'entrée unique des modèles de langage.

Le paramètre 'mode' choisit le module utilisé :
    0 -> modele_local.py  (Ollama, sur la machine)
    1 -> modele_api.py    (Groq, en ligne)
Si 'mode' n'est pas donné, on utilise config.MODE_LLM.
Les deux modules ont les mêmes fonctions : verifier() et generer(messages).
"""
import config
from src.llm import modele_api, modele_local
from src.llm.commun import ErreurLLM, construire_messages

MODULES = {config.MODE_LOCAL: modele_local, config.MODE_API: modele_api}


def choisir_module(mode=None):
    mode = config.MODE_LLM if mode is None else config.valider_mode(mode)
    return MODULES[mode]


def verifier_llm(mode=None):
    """Renvoie (ok, message) : le modèle choisi est-il prêt ?"""
    return choisir_module(mode).verifier()


def generer_reponse(question, passages, mode=None):
    """Renvoie le texte généré. Lève ErreurLLM en cas de problème."""
    if not passages:
        raise ErreurLLM(config.PHRASE_REFUS)     # jamais de réponse sans document
    return choisir_module(mode).generer(construire_messages(question, passages))
