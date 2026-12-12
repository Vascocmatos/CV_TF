import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import main


class CaixaFalsa:
    def __init__(self, classe, coordenadas):
        self.cls = np.array([classe])
        self.conf = np.array([0.9])
        self.xyxy = np.array([coordenadas])


class ResultadoFalso:
    names = {0: "With Helmet", 1: "Without Helmet", 2: "person"}

    def __init__(self, caixas):
        self.boxes = caixas


class TestDetecaoCapacete(unittest.TestCase):
    def test_classifica_rotulos_do_modelo(self):
        self.assertEqual(main.classificar_classe_capacete("helmet"), "helmet")
        self.assertEqual(main.classificar_classe_capacete("no_helmet"), "no_helmet")
        self.assertEqual(main.classificar_classe_capacete("With Helmet"), "helmet")
        self.assertEqual(
            main.classificar_classe_capacete("Without Helmet"), "no_helmet"
        )
        self.assertEqual(
            main.classificar_classe_capacete("No-Helmet"), "no_helmet"
        )
        self.assertIsNone(main.classificar_classe_capacete("person"))

    def test_desenha_e_conta_apenas_classes_de_capacete(self):
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        resultado = ResultadoFalso(
            [
                CaixaFalsa(0, [10, 10, 40, 40]),
                CaixaFalsa(1, [50, 10, 80, 40]),
                CaixaFalsa(2, [10, 50, 80, 90]),
            ]
        )

        contagem = main.desenhar_deteccoes_capacete(imagem, resultado)

        self.assertEqual(contagem, {"helmet": 1, "no_helmet": 1})

    def test_descarrega_modelo_e_confirma_hash(self):
        conteudo = b"pesos de teste"
        hash_valido = hashlib.sha256(conteudo).hexdigest()

        with TemporaryDirectory() as temporario:
            ficheiro_main = Path(temporario) / "main.py"
            with (
                patch.object(main, "__file__", str(ficheiro_main)),
                patch.object(main, "URL_MODELO_CAPACETE", "https://example.test/model.pt"),
                patch.object(main, "HASH_MODELO_CAPACETE", hash_valido),
                patch.object(main, "urlopen", return_value=BytesIO(conteudo)),
            ):
                caminho = main.obter_caminho_modelo_capacete()

            self.assertEqual(caminho.read_bytes(), conteudo)

    def test_rejeita_modelo_com_hash_invalido(self):
        conteudo = b"pesos de teste"
        hash_invalido = "0" * 64

        with TemporaryDirectory() as temporario:
            ficheiro_main = Path(temporario) / "main.py"
            with (
                patch.object(main, "__file__", str(ficheiro_main)),
                patch.object(main, "URL_MODELO_CAPACETE", "https://example.test/model.pt"),
                patch.object(main, "HASH_MODELO_CAPACETE", hash_invalido),
                patch.object(main, "urlopen", return_value=BytesIO(conteudo)),
            ):
                with self.assertRaises(ValueError):
                    main.obter_caminho_modelo_capacete()

            pasta_modelos = Path(temporario) / "weights"
            self.assertEqual(list(pasta_modelos.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
