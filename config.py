"""
Configuration du projet : choix du modèle, chemins, modèles et seuils.
Toutes les valeurs modifiables sont ici, nulle part ailleurs.
"""
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------
# 1. FICHIER .env (facultatif)
# Permet d'écrire la clé Groq dans un fichier .env non envoyé sur GitHub.
# Une variable d'environnement déjà définie reste prioritaire.
# ---------------------------------------------------------------------
def charger_env(fichier=RACINE / ".env"):
    if not fichier.exists():
        return
    # utf-8-sig : accepte aussi un fichier enregistré par le Bloc-notes Windows
    for ligne in fichier.read_text(encoding="utf-8-sig").splitlines():
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#") or "=" not in ligne:
            continue
        nom, valeur = ligne.split("=", 1)
        valeur = valeur.strip().strip("\"'")
        if valeur:
            os.environ.setdefault(nom.strip(), valeur)


charger_env()

# ---------------------------------------------------------------------
# 2. PARAMÈTRE DU MODÈLE : 0 = local (Ollama), 1 = API (Groq)
# Priorité : argument --mode, puis variable MODE_LLM, puis MODE_PAR_DEFAUT.
# ---------------------------------------------------------------------
MODE_LOCAL = 0
MODE_API = 1
MODE_PAR_DEFAUT = MODE_LOCAL          # <-- changez ici : 0 ou 1
NOMS_MODES = {MODE_LOCAL: "Local (Ollama)", MODE_API: "API (Groq)"}


def valider_mode(valeur):
    """Convertit '0' ou '1' en entier. Toute autre valeur est une erreur claire."""
    texte = str(valeur).strip()
    if texte not in ("0", "1"):
        raise ValueError(f"Mode invalide : « {valeur} ». Utilisez 0 (local) ou 1 (API).")
    return int(texte)


def lire_mode(arguments=None):
    """Lit le mode dans '--mode 1' ou '--mode=1', sinon dans MODE_LLM."""
    arguments = sys.argv[1:] if arguments is None else arguments
    for position, argument in enumerate(arguments):
        if argument.startswith("--mode="):
            return valider_mode(argument.split("=", 1)[1])
        if argument == "--mode" and position + 1 < len(arguments):
            return valider_mode(arguments[position + 1])
    return valider_mode(os.environ.get("MODE_LLM", MODE_PAR_DEFAUT))


MODE_LLM = lire_mode()

# ---------------------------------------------------------------------
# 3. CHEMINS ET INDEX
# ---------------------------------------------------------------------
DOSSIER_DATA = RACINE / "data"
DOSSIER_BASE = RACINE / "database" / "chroma_db"
FICHIER_MANIFESTE = RACINE / "database" / "manifeste_index.json"
NOM_COLLECTION = "cmc"
VERSION_INDEX = "2"          # à incrémenter si la façon d'indexer change

# ---------------------------------------------------------------------
# 4. MODÈLES
# ---------------------------------------------------------------------
MODELE_EMBEDDING = "intfloat/multilingual-e5-small"   # commun aux deux modes
MAX_TOKENS_REPONSE = 400
TEMPERATURE = 0.1

# Mode 0 : modèle local
MODELE_LOCAL = "qwen2.5:3b-instruct-q4_K_M"           # plus léger : qwen2.5:1.5b-instruct-q4_K_M
URL_OLLAMA = "http://localhost:11434"
DELAI_OLLAMA_SECONDES = 180

# Mode 1 : API en ligne
MODELE_API = "openai/gpt-oss-20b"
URL_GROQ = "https://api.groq.com/openai/v1/chat/completions"
VARIABLE_CLE_API = "GROQ_API_KEY"
DELAI_API_SECONDES = 60

# ---------------------------------------------------------------------
# 5. DOCUMENTS, DÉCOUPAGE, RECHERCHE
# ---------------------------------------------------------------------
# Pôle unique attribué à tous les documents (décision du projet)
POLE_UNIQUE = "Digital et Intelligence Artificielle"

# Fichiers présents dans data/ mais exclus de l'indexation
FICHIERS_EXCLUS = {"test_long.txt"}

# Découpage des documents
TAILLE_CHUNK = 800
CHEVAUCHEMENT = 120

# Recherche et refus
SEUIL_SIMILARITE = 0.83      # PROVISOIRE : similarité minimale (= 1 - distance cosinus)
NB_PASSAGES = 3
PHRASE_REFUS = "Je ne trouve pas cette information dans les documents CMC."
