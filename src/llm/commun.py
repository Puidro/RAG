"""
Éléments communs aux deux modèles : erreur, consigne système et construction du prompt.
Les deux modes reçoivent exactement le même contexte.
"""
import config


class ErreurLLM(Exception):
    """Le modèle ne peut pas répondre. Le message est destiné à l'utilisateur (sans clé)."""


SYSTEME = (
    "Tu es l'assistant de la CMC. Tu réponds en français. "
    "Tu réponds UNIQUEMENT à partir des extraits fournis. "
    "Si les extraits ne contiennent pas la réponse, réponds exactement : "
    f"« {config.PHRASE_REFUS} » "
    "N'invente rien et n'utilise aucune connaissance extérieure. "
    "Réponds de façon claire et concise."
)


def construire_messages(question, passages):
    """Prépare la consigne système puis les extraits numérotés suivis de la question."""
    extraits = []
    for i, p in enumerate(passages, start=1):
        source = p["fichier"] + (f", page {p['page']}" if p.get("page", -1) > 0 else "")
        extraits.append(f"[{i}] ({source}) {p['texte']}")
    contenu = "Extraits des documents CMC :\n" + "\n\n".join(extraits)
    contenu += f"\n\nQuestion : {question}"
    return [{"role": "system", "content": SYSTEME}, {"role": "user", "content": contenu}]
