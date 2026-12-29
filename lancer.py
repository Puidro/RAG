"""
Lance le projet avec le modèle choisi.

    python lancer.py 0     modèle local (Ollama)
    python lancer.py 1     API (Groq)
    python lancer.py       demande le choix au clavier
"""
import os
import subprocess
import sys

import config


def demander_mode():
    reponse = input("Modèle : 0 = local (Ollama), 1 = API (Groq). "
                    f"[Entrée = {config.MODE_LLM}] : ").strip()
    return reponse or config.MODE_LLM


def main():
    # 1. Lire et vérifier le paramètre
    try:
        mode = config.valider_mode(sys.argv[1] if len(sys.argv) > 1 else demander_mode())
    except ValueError as erreur:
        sys.exit(str(erreur))
    os.environ["MODE_LLM"] = str(mode)
    print(f"Mode {mode} : {config.NOMS_MODES[mode]}")

    # 2. Construire ou mettre à jour l'index des documents
    python = sys.executable
    if subprocess.run([python, "scripts/index_documents.py"], cwd=config.RACINE).returncode != 0:
        sys.exit("L'indexation a échoué (voir le message ci-dessus).")

    # 3. Démarrer l'interface Streamlit
    try:
        subprocess.run([python, "-m", "streamlit", "run", "app.py", "--", "--mode", str(mode)],
                       cwd=config.RACINE)
    except KeyboardInterrupt:
        print("\nArrêt de l'assistant.")


if __name__ == "__main__":
    main()
