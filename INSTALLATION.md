# Installation : toutes les bibliothèques et les modèles

## 1. Prérequis
- **Python 3.12** (version utilisée pour le projet) : https://www.python.org/downloads/
  Sous Windows, cochez « Add python.exe to PATH ».
- Une connexion internet pour l'installation et le premier lancement.
- **Git** (pour télécharger le projet) : https://git-scm.com/downloads

## 2. Télécharger le projet
```bash
git clone https://github.com/VOTRE_NOM/cmc-assistant.git
cd cmc-assistant
```

## 3. Installer les bibliothèques

### Windows (le plus simple)
Double-cliquez sur `INSTALLER.bat`.

### Windows (à la main)
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Linux
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### macOS
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch
pip install -r requirements.txt
```

## 4. Les bibliothèques et leur rôle
| Bibliothèque | Rôle |
|---|---|
| `torch` | Calcul utilisé par le modèle d'embeddings (version CPU) |
| `sentence-transformers` | Transforme les textes en vecteurs |
| `chromadb` | Base de données vectorielle |
| `langchain-text-splitters` | Découpe les documents en passages |
| `pypdf` | Lit les fichiers PDF |
| `python-docx` | Lit les fichiers Word |
| `streamlit` | Interface web du chat |
| `requests` | Appels à Ollama et à Groq |
| `numpy` | Calcul numérique (tests) |

Vérifier l'installation : `pip list`

Le modèle d'embeddings `intfloat/multilingual-e5-small` est téléchargé automatiquement au
premier lancement (quelques centaines de Mo).

## 5. Mode 0 : modèle local (Ollama)
1. Installez Ollama : https://ollama.com/download
2. Téléchargez le modèle :
```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
```
3. Laissez l'application Ollama ouverte.

## 6. Mode 1 : API (Groq)
1. Créez une clé gratuite : https://console.groq.com/keys
2. Copiez `.env.example` sous le nom `.env`.
3. Écrivez la clé après `GROQ_API_KEY=`. **Ne partagez jamais ce fichier.**

## 7. Lancer
```bash
python lancer.py 0     # modèle local
python lancer.py 1     # API
```
Sous Windows : `LANCER.bat 0`, `LANCER.bat 1`, ou double-clic (la question est posée).
