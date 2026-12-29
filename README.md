# Assistant intelligent CMC (RAG)

Chatbot qui répond aux questions sur les formations de la CMC à partir de ses documents, avec
les sources affichées. Il refuse de répondre quand l'information n'est pas dans les documents.

Le modèle qui rédige la réponse se choisit avec **un paramètre** :

| Paramètre | Modèle | Besoin |
|---|---|---|
| `0` | Local : Ollama (`qwen2.5:3b-instruct-q4_K_M`) | Ollama installé |
| `1` | API : Groq (`openai/gpt-oss-20b`) | Clé `GROQ_API_KEY` et internet |

## Démarrage rapide
Installation complète : voir [INSTALLATION.md](INSTALLATION.md). Puis :
```bash
python lancer.py 0     # local
python lancer.py 1     # API
```
Le paramètre peut aussi être changé dans la barre latérale de l'interface, ou fixé par défaut
avec `MODE_LLM=0` / `MODE_LLM=1` dans le fichier `.env`.

## Structure
```text
cmc-assistant/
├── lancer.py               Lancement avec le paramètre 0 ou 1
├── app.py                  Interface Streamlit
├── config.py               Paramètre du modèle et toutes les constantes
├── src/
│   ├── assistant.py        Relie NLU, dialogue, RAG et modèle
│   ├── nlu.py              Intentions, filières, fautes de frappe
│   ├── dialogue.py         Orientation en 4 questions
│   ├── rag.py              Lecture, découpage, recherche, contrôle de couverture
│   ├── texte.py            Outils de texte
│   └── llm/
│       ├── __init__.py     Choix du modèle selon le paramètre
│       ├── commun.py       Consigne et prompt communs
│       ├── modele_local.py Mode 0 (Ollama)
│       └── modele_api.py   Mode 1 (Groq)
├── scripts/                Indexation, évaluation, comparaison des temps
├── tests/                  Tests automatiques
└── data/                   Documents CMC
```

## Parcours d'une question
1. `nlu.py` reconnaît l'intention (salutation, question, orientation, secrétariat, hors sujet).
2. `rag.py` retrouve les 3 passages les plus proches dans ChromaDB.
3. Si la similarité est trop faible ou un mot important est absent : refus.
4. Sinon le modèle choisi (0 ou 1) rédige la réponse à partir de ces passages.

## Tests et mesures
```bash
python -m unittest discover -s tests -t .     # tests
python scripts/evaluer_intentions.py          # classificateur d'intention
python scripts/comparer_llm.py                # temps : local contre API
```
`test_recherche_reelle.py` utilise le vrai modèle d'embeddings : il est ignoré tant que
l'index n'est pas construit.

## Limites connues
- Le seuil de similarité (0,83) est provisoire.
- Le contrôle des mots absents peut refuser une question formulée très différemment.
- Le jeu d'évaluation des intentions a été écrit avec les règles : son score est optimiste.
- En mode 1, la question, les extraits et les réponses d'orientation sont envoyés à Groq.
- L'offre gratuite de Groq est limitée : https://console.groq.com/docs/rate-limits
