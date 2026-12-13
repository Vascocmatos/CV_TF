import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import main


class CaixaFalsa:
    def __init__(self, classe, coordenadas, confianca=0.9):
        self.cls = np.array([classe])
        self.conf = np.array([confianca])
        self.xyxy = np.array([coordenadas])


class ResultadoFalso:
    names = {
        0: "With Helmet",
        1: "Without Helmet",
        2: "person",
        3: "head",
        4: "helmet",
    }

    def __init__(self, caixas):
        self.boxes = caixas


class MarcoFalso:
    def __init__(self, x, y):
        self.x = x
        self.y = y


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
        self.assertEqual(main.classificar_classe_capacete("head"), "no_helmet")
        self.assertIsNone(main.classificar_classe_capacete("person"))

    def test_interpreta_classes_do_modelo_treinado(self):
        resultado = ResultadoFalso(
            [
                CaixaFalsa(3, [10, 10, 40, 40]),
                CaixaFalsa(4, [50, 10, 80, 40]),
                CaixaFalsa(2, [10, 50, 80, 90]),
            ]
        )

        deteccoes = main.extrair_deteccoes_capacete(resultado)

        self.assertEqual(
            [deteccao["estado"] for deteccao in deteccoes],
            ["no_helmet", "helmet"],
        )

    def test_marca_deteccoes_com_baixa_confianca_como_incertas(self):
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        resultado = ResultadoFalso(
            [
                CaixaFalsa(0, [10, 10, 40, 40], confianca=0.54),
                CaixaFalsa(1, [50, 10, 80, 40], confianca=0.55),
            ]
        )

        deteccoes = main.extrair_deteccoes_capacete(resultado)
        contagem = main.desenhar_deteccoes_capacete(imagem, deteccoes)

        self.assertEqual(
            contagem, {"helmet": 0, "no_helmet": 1, "uncertain": 1}
        )

    def test_nao_conclui_sem_capacete_quando_nao_ha_deteccoes(self):
        self.assertEqual(
            main.estado_candidato_capacete(
                {"helmet": 0, "no_helmet": 0, "uncertain": 0}
            ),
            "uncertain",
        )

    def test_estabiliza_estado_e_evitar_troca_com_detecoes_alternadas(self):
        estabilizador = main.EstabilizadorEstadoCapacete()
        instante = 0.0
        estados = []

        for _ in range(10):
            estados.append(estabilizador.atualizar("helmet", instante))
            instante += 0.05
        for _ in range(4):
            estados.append(estabilizador.atualizar("no_helmet", instante))
            instante += 0.05

        self.assertEqual(estados[9], "helmet")
        self.assertEqual(estados[-1], "confirming")

    def test_sem_capacete_tem_prioridade_em_deteccao_mista(self):
        estado = main.estado_candidato_capacete(
            {"helmet": 1, "no_helmet": 1, "uncertain": 0}
        )
        self.assertEqual(estado, "no_helmet")

    def test_desenha_e_conta_classes_de_capacete(self):
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        resultado = ResultadoFalso(
            [
                CaixaFalsa(0, [10, 10, 40, 40]),
                CaixaFalsa(1, [50, 10, 80, 40]),
                CaixaFalsa(2, [10, 50, 80, 90]),
            ]
        )

        deteccoes = main.extrair_deteccoes_capacete(resultado)
        contagem = main.desenhar_deteccoes_capacete(imagem, deteccoes)

        self.assertEqual(
            contagem, {"helmet": 1, "no_helmet": 1, "uncertain": 0}
        )

    def test_associa_estado_certo_a_cada_rosto(self):
        rostos = [
            [
                MarcoFalso(0.20, 0.33),
                MarcoFalso(0.30, 0.67),
            ],
            [
                MarcoFalso(0.70, 0.33),
                MarcoFalso(0.80, 0.67),
            ],
        ]
        resultado = ResultadoFalso(
            [
                CaixaFalsa(0, [45, 20, 55, 40]),
                CaixaFalsa(1, [145, 20, 155, 40]),
            ]
        )
        deteccoes = main.extrair_deteccoes_capacete(resultado)

        estados = main.associar_deteccoes_aos_rostos(
            rostos, deteccoes, largura=200, altura=120
        )

        self.assertEqual(estados, ["helmet", "no_helmet"])

    def test_nao_associa_a_mesma_deteccao_a_varios_rostos(self):
        rostos = [
            [
                MarcoFalso(0.20, 0.33),
                MarcoFalso(0.30, 0.67),
            ],
            [
                MarcoFalso(0.35, 0.33),
                MarcoFalso(0.45, 0.67),
            ],
        ]
        resultado = ResultadoFalso(
            [CaixaFalsa(1, [65, 20, 75, 40])]
        )
        deteccoes = main.extrair_deteccoes_capacete(resultado)

        estados = main.associar_deteccoes_aos_rostos(
            rostos, deteccoes, largura=200, altura=120
        )

        self.assertEqual(estados.count("no_helmet"), 1)

    def test_seleciona_apenas_deteccao_mais_confiante_por_rosto(self):
        rosto = [
            MarcoFalso(0.20, 0.33),
            MarcoFalso(0.30, 0.67),
        ]
        resultado = ResultadoFalso(
            [
                CaixaFalsa(0, [45, 20, 55, 40], confianca=0.82),
                CaixaFalsa(1, [46, 21, 56, 41], confianca=0.93),
            ]
        )
        deteccoes = main.extrair_deteccoes_capacete(resultado)

        selecionadas = main.selecionar_deteccoes_por_rosto(
            [rosto], deteccoes, largura=200, altura=120
        )
        imagem = np.zeros((120, 200, 3), dtype=np.uint8)
        contagem = main.desenhar_deteccoes_capacete(
            imagem, [deteccao for deteccao in selecionadas if deteccao]
        )

        self.assertEqual(len([d for d in selecionadas if d]), 1)
        self.assertEqual(selecionadas[0]["estado"], "no_helmet")
        self.assertEqual(selecionadas[0]["confianca"], 0.93)
        self.assertEqual(
            contagem, {"helmet": 0, "no_helmet": 1, "uncertain": 0}
        )

    def test_suavizacao_tem_pistas_separadas_para_varios_rostos(self):
        suavizador = main.SuavizadorCapacetesVirtuais()
        suavizador.iniciar_frame(0.0)
        primeiro_id, _ = suavizador.obter_pontos_anteriores(
            (50, 60), 0.0, largura=200
        )
        segundo_id, _ = suavizador.obter_pontos_anteriores(
            (150, 60), 0.0, largura=200
        )
        suavizador.guardar_pontos(primeiro_id, np.array([[1.0, 1.0]]))
        suavizador.guardar_pontos(segundo_id, np.array([[2.0, 2.0]]))

        suavizador.iniciar_frame(0.1)
        id_segundo, pontos_segundo = suavizador.obter_pontos_anteriores(
            (151, 60), 0.1, largura=200
        )
        id_primeiro, pontos_primeiro = suavizador.obter_pontos_anteriores(
            (51, 60), 0.1, largura=200
        )

        self.assertEqual(id_primeiro, primeiro_id)
        self.assertEqual(id_segundo, segundo_id)
        np.testing.assert_array_equal(pontos_primeiro, [[1.0, 1.0]])
        np.testing.assert_array_equal(pontos_segundo, [[2.0, 2.0]])

    def test_virtual_so_e_elegivel_para_rosto_confirmado_sem_capacete(self):
        self.assertTrue(
            main.deve_desenhar_capacete_virtual("no_helmet", True)
        )
        self.assertFalse(main.deve_desenhar_capacete_virtual("helmet", True))
        self.assertFalse(
            main.deve_desenhar_capacete_virtual("uncertain", True)
        )
        self.assertFalse(
            main.deve_desenhar_capacete_virtual("no_helmet", False)
        )

    def test_ciclo_de_cores_inclui_azul_e_volta_ao_inicio(self):
        indices = [0]
        for _ in range(len(main.CORES_CAPACETE)):
            indices.append(main.proxima_cor_capacete(indices[-1]))

        self.assertEqual(indices, [0, 1, 2, 0])
        self.assertEqual(main.CORES_CAPACETE[2][0], "AZUL")

    def test_estado_por_rosto_exige_consenso_e_remove_virtual_com_capacete(self):
        suavizador = main.SuavizadorCapacetesVirtuais()
        suavizador.iniciar_frame(0.0)
        identificador, _ = suavizador.obter_pontos_anteriores(
            (50, 60), 0.0, largura=200
        )

        estados = [
            suavizador.atualizar_estado(
                identificador, "no_helmet", instante
            )
            for instante in (0.0, 0.1, 0.2, 0.3)
        ]
        estado_confirmado = suavizador.atualizar_estado(
            identificador, "no_helmet", 0.4
        )
        estado_com_capacete = suavizador.atualizar_estado(
            identificador, "helmet", 0.5
        )

        self.assertEqual(estados, ["uncertain"] * 4)
        self.assertEqual(estado_confirmado, "no_helmet")
        self.assertEqual(estado_com_capacete, "helmet")

    def test_desenha_painel_estado(self):
        imagem = np.zeros((480, 640, 3), dtype=np.uint8)
        main.desenhar_painel_estado_capacete(
            imagem,
            "no_helmet",
            {"helmet": 0, "no_helmet": 1, "uncertain": 0},
        )

        self.assertTrue(np.any(imagem))

    def test_descarrega_modelo_e_confirma_hash(self):
        conteudo = b"pesos de teste"
        hash_valido = hashlib.sha256(conteudo).hexdigest()

        with TemporaryDirectory() as temporario:
            ficheiro_main = Path(temporario) / "main.py"
            with (
                patch.object(main, "__file__", str(ficheiro_main)),
                patch.object(main, "CAMINHOS_MODELO_CAPACETE_TREINADO", ()),
                patch.object(main, "URL_MODELO_CAPACETE", "https://example.test/model.pt"),
                patch.object(main, "HASH_MODELO_CAPACETE", hash_valido),
                patch.object(main, "urlopen", return_value=BytesIO(conteudo)),
            ):
                caminho = main.obter_caminho_modelo_capacete()

            self.assertEqual(caminho.read_bytes(), conteudo)

    def test_prefere_checkpoint_treinado_se_existir(self):
        with TemporaryDirectory() as temporario:
            pasta_projeto = Path(temporario)
            caminho_treinado = (
                pasta_projeto
                / "runs"
                / "detect"
                / "runs"
                / "detect"
                / "hard_hat_v1"
                / "weights"
                / "best.pt"
            )
            caminho_treinado.parent.mkdir(parents=True)
            caminho_treinado.write_bytes(b"checkpoint treinado")

            with (
                patch.object(
                    main,
                    "CAMINHOS_MODELO_CAPACETE_TREINADO",
                    (caminho_treinado,),
                ),
                patch.object(main, "urlopen") as urlopen,
            ):
                caminho = main.obter_caminho_modelo_capacete()

            self.assertEqual(caminho, caminho_treinado)
            urlopen.assert_not_called()

    def test_rejeita_modelo_com_hash_invalido(self):
        conteudo = b"pesos de teste"
        hash_invalido = "0" * 64

        with TemporaryDirectory() as temporario:
            ficheiro_main = Path(temporario) / "main.py"
            with (
                patch.object(main, "__file__", str(ficheiro_main)),
                patch.object(main, "CAMINHOS_MODELO_CAPACETE_TREINADO", ()),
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
