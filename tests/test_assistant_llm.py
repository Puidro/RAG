"""
Tests de l'orchestration et des erreurs, sans modèle réel :
le RAG et les modèles sont remplacés par des fausses fonctions (mocks).
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import assistant, llm, rag  # noqa: E402
from src.llm import modele_api, modele_local  # noqa: E402
from src.rag import ErreurEmbedding, ErreurIndex  # noqa: E402

PASSAGE_BON = {"texte": "Le pôle Design forme des graphistes.", "fichier": "pole_design.docx",
               "page": -1, "pole": config.POLE_UNIQUE, "pole_origine": "Design",
               "filiere": "", "section": "Presentation Du Pole : Design", "similarite": 0.91}
PASSAGE_FAIBLE = dict(PASSAGE_BON, similarite=0.70)


class TestOrchestration(unittest.TestCase):

    def setUp(self):
        self.etat = assistant.nouvel_etat()

    def test_salutation_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("Bonjour", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "salutation")

    def test_ca_va_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("cv", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "politesse")
        self.assertIn("Je vais bien", r["texte"])

    def test_hors_sujet_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("Quelle est la recette de la pizza ?", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "hors_sujet")

    def test_similarite_insuffisante_donne_refus(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_FAIBLE]), \
             mock.patch.object(llm, "generer_reponse") as genere:
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        genere.assert_not_called()
        self.assertEqual(r["texte"], config.PHRASE_REFUS)

    def test_termes_absents_donnent_refus_sans_llm(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse") as genere:
            r = assistant.traiter_message("Quel est le salaire moyen en design ?", self.etat)
        genere.assert_not_called()
        self.assertIn("salaire", r["texte"])

    def test_reponse_avec_sources(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value="Le pôle Design forme des graphistes."):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertEqual(r["texte"], "Le pôle Design forme des graphistes.")
        self.assertEqual(r["sources"][0]["fichier"], "pole_design.docx")
        self.assertIsNone(r["sources"][0]["page"])

    def test_refus_du_llm_repris_comme_refus(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value=config.PHRASE_REFUS):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertEqual(r["intention"], "refus")
        self.assertEqual(r["sources"], [])

    def test_index_absent_message_clair(self):
        with mock.patch.object(rag, "rechercher", side_effect=ErreurIndex("Index absent.")):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertTrue(r["erreur"])
        self.assertEqual(r["texte"], "Index absent.")

    def test_modele_embedding_indisponible_message_clair(self):
        with mock.patch.object(rag, "rechercher", side_effect=ErreurEmbedding("Modèle absent.")):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertTrue(r["erreur"])

    def test_orientation_complete_avec_limites(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value="Le design peut convenir."):
            assistant.traiter_message("Peux-tu me conseiller une formation ?", self.etat)
            assistant.traiter_message("le design", self.etat)
            assistant.traiter_message("passer", self.etat)
            assistant.traiter_message("bac", self.etat)
            r = assistant.traiter_message("passer", self.etat)
        self.assertEqual(r["intention"], "orientation")
        self.assertIn("Limites de cette recommandation", r["texte"])
        self.assertFalse(self.etat["dialogue"]["actif"])

    def test_reinitialisation_pendant_dialogue(self):
        assistant.traiter_message("Peux-tu me conseiller ?", self.etat)
        r = assistant.traiter_message("réinitialiser", self.etat)
        self.assertEqual(r["intention"], "reinitialisation")
        self.assertFalse(self.etat["dialogue"]["actif"])


class TestGroq(unittest.TestCase):
    """Tests de l'intégration Groq avec des réponses simulées (aucun appel réel, aucune clé réelle)."""
    CLE_FACTICE = "gsk_TEST_NE_PAS_UTILISER_0000"

    def setUp(self):
        self.env = mock.patch.dict("os.environ", {config.VARIABLE_CLE_API: self.CLE_FACTICE})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    @staticmethod
    def reponse_http(code, contenu=None, entetes=None):
        faux = mock.Mock(status_code=code, headers=entetes or {})
        faux.json.return_value = {"choices": [{"message": {"content": contenu or ""}}]}
        return faux

    def test_cle_absente_message_clair_sans_appel(self):
        with mock.patch.dict("os.environ", {}, clear=True), \
             mock.patch.object(modele_api.requests, "post") as post:
            ok, message = llm.verifier_llm(1)
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON], 1)
        post.assert_not_called()
        self.assertFalse(ok)
        self.assertIn("GROQ_API_KEY", message)
        self.assertIn("GROQ_API_KEY", str(contexte.exception))

    def test_verifier_llm_sans_appel_reseau(self):
        with mock.patch.object(modele_api.requests, "post") as post, \
             mock.patch.object(modele_api.requests, "get") as get:
            ok, _ = llm.verifier_llm(1)
        post.assert_not_called()
        get.assert_not_called()
        self.assertTrue(ok)

    def test_reponse_reussie(self):
        with mock.patch.object(modele_api.requests, "post", return_value=self.reponse_http(200, "Le pôle Design forme des graphistes.")):
            texte = llm.generer_reponse("Que forme le pôle Design ?", [PASSAGE_BON], 1)
        self.assertEqual(texte, "Le pôle Design forme des graphistes.")

    def test_requete_bien_formee(self):
        with mock.patch.object(modele_api.requests, "post", return_value=self.reponse_http(200, "ok")) as post:
            llm.generer_reponse("Que forme le pôle Design ?", [PASSAGE_BON], 1)
        corps = post.call_args.kwargs["json"]
        entetes = post.call_args.kwargs["headers"]
        self.assertEqual(post.call_args.args[0], config.URL_GROQ)
        self.assertEqual(corps["model"], config.MODELE_API)
        self.assertEqual(entetes["Authorization"], "Bearer " + self.CLE_FACTICE)
        self.assertLessEqual(corps["max_completion_tokens"], 400)
        self.assertEqual(post.call_args.kwargs["timeout"], config.DELAI_API_SECONDES)

    def test_erreur_401(self):
        with mock.patch.object(modele_api.requests, "post", return_value=self.reponse_http(401)):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON], 1)
        self.assertIn("refusée", str(contexte.exception))

    def test_erreur_429_limite_gratuite(self):
        reponse = self.reponse_http(429, entetes={"retry-after": "12"})
        with mock.patch.object(modele_api.requests, "post", return_value=reponse):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON], 1)
        self.assertIn("Limite gratuite", str(contexte.exception))
        self.assertIn("12", str(contexte.exception))

    def test_timeout(self):
        with mock.patch.object(modele_api.requests, "post", side_effect=requests.Timeout()):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON], 1)
        self.assertIn("délai", str(contexte.exception))

    def test_connexion_coupee(self):
        with mock.patch.object(modele_api.requests, "post", side_effect=requests.ConnectionError()):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON], 1)
        self.assertIn("connexion", str(contexte.exception))

    def test_reponse_vide_ou_inattendue(self):
        faux = mock.Mock(status_code=200, headers={})
        faux.json.return_value = {"autre": "chose"}
        with mock.patch.object(modele_api.requests, "post", return_value=faux):
            with self.assertRaises(llm.ErreurLLM):
                llm.generer_reponse("q", [PASSAGE_BON], 1)

    def test_la_cle_n_apparait_jamais_dans_les_messages(self):
        messages = []
        for effet in [requests.Timeout(), requests.ConnectionError()]:
            with mock.patch.object(modele_api.requests, "post", side_effect=effet):
                try:
                    llm.generer_reponse("q", [PASSAGE_BON], 1)
                except llm.ErreurLLM as erreur:
                    messages.append(str(erreur))
        for code in [401, 429, 500]:
            with mock.patch.object(modele_api.requests, "post", return_value=self.reponse_http(code)):
                try:
                    llm.generer_reponse("q", [PASSAGE_BON], 1)
                except llm.ErreurLLM as erreur:
                    messages.append(str(erreur))
        self.assertTrue(messages)
        for m in messages:
            self.assertNotIn(self.CLE_FACTICE, m)
            self.assertNotIn("gsk_", m)


class TestOllama(unittest.TestCase):
    """Mode 0 avec des réponses simulées (Ollama n'a pas besoin d'être installé)."""

    def test_ollama_arrete(self):
        with mock.patch.object(modele_local.requests, "get", side_effect=requests.ConnectionError()):
            ok, message = llm.verifier_llm(0)
        self.assertFalse(ok)
        self.assertIn("pas démarré", message)

    def test_modele_non_installe(self):
        faux = mock.Mock(status_code=200)
        faux.json.return_value = {"models": [{"name": "autre:latest"}]}
        with mock.patch.object(modele_local.requests, "get", return_value=faux):
            ok, message = llm.verifier_llm(0)
        self.assertFalse(ok)
        self.assertIn("ollama pull", message)

    def test_reponse_reussie(self):
        faux = mock.Mock(status_code=200)
        faux.json.return_value = {"message": {"content": " Des graphistes. "}}
        with mock.patch.object(modele_local.requests, "post", return_value=faux) as post:
            self.assertEqual(llm.generer_reponse("q", [PASSAGE_BON], 0), "Des graphistes.")
        self.assertEqual(post.call_args.kwargs["json"]["model"], config.MODELE_LOCAL)

    def test_connexion_coupee(self):
        with mock.patch.object(modele_local.requests, "post", side_effect=requests.ConnectionError()):
            with self.assertRaises(llm.ErreurLLM):
                llm.generer_reponse("q", [PASSAGE_BON], 0)


class TestParametreMode(unittest.TestCase):
    """Le paramètre 0 / 1 choisit bien le modèle."""

    def test_mode_0_appelle_le_local_seulement(self):
        with mock.patch.object(modele_local, "generer", return_value="local") as local, \
             mock.patch.object(modele_api, "generer") as api:
            self.assertEqual(llm.generer_reponse("q", [PASSAGE_BON], 0), "local")
        local.assert_called_once()
        api.assert_not_called()

    def test_mode_1_appelle_l_api_seulement(self):
        with mock.patch.object(modele_api, "generer", return_value="api") as api, \
             mock.patch.object(modele_local, "generer") as local:
            self.assertEqual(llm.generer_reponse("q", [PASSAGE_BON], 1), "api")
        api.assert_called_once()
        local.assert_not_called()

    def test_le_mode_de_la_session_est_transmis(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value="ok") as genere:
            assistant.traiter_message("Que forme le pôle Design ?", assistant.nouvel_etat(1))
        self.assertEqual(genere.call_args.args[2], 1)

    def test_lecture_du_parametre(self):
        self.assertEqual(config.lire_mode(["--mode", "1"]), 1)
        self.assertEqual(config.lire_mode(["--mode=0"]), 0)
        with mock.patch.dict("os.environ", {"MODE_LLM": "1"}):
            self.assertEqual(config.lire_mode([]), 1)

    def test_valeur_invalide_refusee(self):
        with self.assertRaises(ValueError):
            config.valider_mode("2")


if __name__ == "__main__":
    unittest.main()
