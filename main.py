import hashlib
import shutil
import tempfile
import time
from collections import Counter, deque
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


URL_MODELO_CAPACETE = (
    "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/"
    "59b68b03b60314badb0c19ebcc3b95baa8241cf8/best.pt"
)
HASH_MODELO_CAPACETE = (
    "c8eb324e365cf4faeab491d9cc301535ec745171b55e8b1acadea62be5101a9d"
)
CAMINHOS_MODELO_CAPACETE_TREINADO = (
    Path(__file__).resolve().parent
    / "runs"
    / "detect"
    / "runs"
    / "detect"
    / "hard_hat_v1"
    / "weights"
    / "best.pt",
    Path(__file__).resolve().parent
    / "runs"
    / "detect"
    / "hard_hat_v1"
    / "weights"
    / "best.pt",
    Path(__file__).resolve().parent / "weights" / "helmet_detector_trained.pt",
)
CONFIANCA_MINIMA_CAPACETE = 0.10
CONFIANCA_CAPACETE_CONFIAVEL = 0.55
CORES_CAPACETE = (
    ("AMARELO", (0, 200, 255)),
    ("VERDE", (0, 255, 0)),
    ("AZUL", (255, 0, 0)),
)


def proxima_cor_capacete(indice_atual):
    return (indice_atual + 1) % len(CORES_CAPACETE)


class GestoNoInicio:
    """Gera um único evento por reconhecimento contínuo de um gesto."""

    def __init__(self, nome_gesto, tempo_liberacao=0.25):
        self.nome_gesto = nome_gesto
        self.tempo_liberacao = tempo_liberacao
        self.ativo = False
        self.inicio_liberacao = None

    def atualizar(self, gesto, instante):
        """Ativa na deteção inicial e rearma após o gesto desaparecer."""
        if gesto == self.nome_gesto:
            self.inicio_liberacao = None
            if not self.ativo:
                self.ativo = True
                return True
            return False

        if self.ativo:
            if self.inicio_liberacao is None:
                self.inicio_liberacao = instante
            elif instante - self.inicio_liberacao >= self.tempo_liberacao:
                self.ativo = False
                self.inicio_liberacao = None

        return False


def classificar_classe_capacete(nome_classe):
    """Converte os nomes do modelo num estado simples de uso de capacete."""
    nome = nome_classe.casefold().replace("-", "_").replace(" ", "_")
    if nome in ("helmet", "with_helmet", "withhelmet"):
        return "helmet"
    if nome in (
        "head",
        "no_helmet",
        "nohelmet",
        "without_helmet",
        "withouthelmet",
    ):
        return "no_helmet"
    return None


def _sha256(caminho):
    digest = hashlib.sha256()
    with caminho.open("rb") as ficheiro:
        for bloco in iter(lambda: ficheiro.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def obter_caminho_modelo_capacete():
    """Prefere os pesos treinados localmente e valida o fallback descarregado."""
    for caminho_treinado in CAMINHOS_MODELO_CAPACETE_TREINADO:
        if caminho_treinado.is_file():
            return caminho_treinado

    caminho = Path(__file__).resolve().parent / "weights" / "helmet_detector.pt"
    if caminho.exists():
        if _sha256(caminho) != HASH_MODELO_CAPACETE:
            raise ValueError(
                f"O ficheiro do modelo em {caminho} não corresponde ao modelo "
                "esperado. Remove-o para voltar a descarregar uma cópia válida."
            )
        return caminho

    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho_temporario = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=caminho.parent, suffix=".part", delete=False
        ) as ficheiro_temporario:
            caminho_temporario = Path(ficheiro_temporario.name)
            with urlopen(URL_MODELO_CAPACETE, timeout=60) as resposta:
                shutil.copyfileobj(resposta, ficheiro_temporario)

        if _sha256(caminho_temporario) != HASH_MODELO_CAPACETE:
            raise ValueError(
                "O hash do modelo de capacete descarregado não corresponde "
                "ao esperado; o ficheiro não será utilizado."
            )

        caminho_temporario.replace(caminho)
        return caminho
    except (OSError, URLError) as erro:
        raise RuntimeError(
            "Não foi possível descarregar o modelo de capacete. "
            "Verifica a ligação à internet e tenta novamente."
        ) from erro
    finally:
        if caminho_temporario is not None and caminho_temporario.exists():
            caminho_temporario.unlink()


def extrair_deteccoes_capacete(resultado):
    """Extrai classe, score e caixa de cada deteção relevante."""
    deteccoes = []
    for caixa in resultado.boxes:
        nome_classe = resultado.names[int(caixa.cls[0])]
        estado = classificar_classe_capacete(nome_classe)
        if estado is None:
            continue

        confianca = float(caixa.conf[0])
        if confianca < CONFIANCA_CAPACETE_CONFIAVEL:
            estado = "uncertain"
        coordenadas = tuple(map(int, caixa.xyxy[0].tolist()))
        deteccoes.append(
            {
                "estado": estado,
                "confianca": confianca,
                "caixa": coordenadas,
            }
        )
    return deteccoes


def desenhar_deteccoes_capacete(imagem, deteccoes):
    """Desenha as deteções de capacete e devolve a contagem por classe."""
    contagem = {"helmet": 0, "no_helmet": 0, "uncertain": 0}
    nomes = {
        "helmet": ("COM CAPACETE", (0, 200, 0)),
        "no_helmet": ("SEM CAPACETE", (0, 0, 255)),
        "uncertain": ("INCERTO", (0, 165, 255)),
    }

    for deteccao in deteccoes:
        estado = deteccao["estado"]
        confianca = deteccao["confianca"]
        x1, y1, x2, y2 = deteccao["caixa"]
        contagem[estado] += 1
        rotulo, cor = nomes[estado]
        cv2.rectangle(imagem, (x1, y1), (x2, y2), cor, 2)
        cv2.putText(
            imagem,
            f"{rotulo} SCORE {confianca:.2f}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            cor,
            2,
        )

    return contagem


def limites_rosto(pontos_faciais, largura, altura):
    """Obtém os limites da face em píxeis a partir dos marcos normalizados."""
    xs = [marco.x * largura for marco in pontos_faciais]
    ys = [marco.y * altura for marco in pontos_faciais]
    return min(xs), min(ys), max(xs), max(ys)


def selecionar_deteccoes_por_rosto(rostos, deteccoes, largura, altura):
    """Seleciona no máximo uma deteção por rosto, privilegiando a confiança."""
    regioes_cabeca = []
    for rosto in rostos:
        x1, y1, x2, y2 = limites_rosto(rosto, largura, altura)
        largura_face = max(x2 - x1, 1.0)
        altura_face = max(y2 - y1, 1.0)
        regioes_cabeca.append(
            (
                x1 - largura_face * 0.5,
                y1 - altura_face * 0.9,
                x2 + largura_face * 0.5,
                y1 + altura_face * 0.8,
                (x1 + x2) / 2,
                y1 + altura_face * 0.1,
                largura_face,
                altura_face,
            )
        )

    deteccoes_por_rosto = [None for _ in rostos]
    pontuacoes_por_rosto = [None for _ in rostos]
    for deteccao in deteccoes:
        x1, y1, x2, y2 = deteccao["caixa"]
        centro_x = (x1 + x2) / 2
        centro_y = (y1 + y2) / 2
        candidatos = []

        for indice, regiao in enumerate(regioes_cabeca):
            rx1, ry1, rx2, ry2, centro_face_x, centro_cabeca_y, fw, fh = regiao
            if rx1 <= centro_x <= rx2 and ry1 <= centro_y <= ry2:
                distancia = (
                    abs(centro_x - centro_face_x) / fw
                    + abs(centro_y - centro_cabeca_y) / fh
                )
                candidatos.append((distancia, indice))

        if candidatos:
            distancia, indice_rosto = min(candidatos)
            pontuacao = (
                deteccao["confianca"],
                deteccao["estado"] != "uncertain",
                -distancia,
            )
            pontuacao_atual = pontuacoes_por_rosto[indice_rosto]
            if pontuacao_atual is None or pontuacao > pontuacao_atual:
                deteccoes_por_rosto[indice_rosto] = deteccao
                pontuacoes_por_rosto[indice_rosto] = pontuacao

    return deteccoes_por_rosto


def associar_deteccoes_aos_rostos(rostos, deteccoes, largura, altura):
    deteccoes_por_rosto = selecionar_deteccoes_por_rosto(
        rostos, deteccoes, largura, altura
    )
    return [
        deteccao["estado"] if deteccao is not None else "uncertain"
        for deteccao in deteccoes_por_rosto
    ]


class SuavizadorCapacetesVirtuais:
    """Mantém a suavização associada à face correta entre frames."""

    def __init__(self):
        self.pistas = {}
        self.proximo_id = 0
        self.usadas_no_frame = set()

    def iniciar_frame(self, instante):
        self.usadas_no_frame.clear()
        expiradas = [
            identificador
            for identificador, pista in self.pistas.items()
            if instante - pista["instante"] > 1.0
        ]
        for identificador in expiradas:
            del self.pistas[identificador]

    def obter_pontos_anteriores(self, centro, instante, largura):
        centro = np.asarray(centro, dtype=np.float32)
        candidatos = []
        for identificador, pista in self.pistas.items():
            if identificador in self.usadas_no_frame:
                continue
            distancia = float(np.linalg.norm(centro - pista["centro"]))
            if distancia <= max(40.0, largura * 0.12):
                candidatos.append((distancia, identificador))

        if candidatos:
            _, identificador = min(candidatos)
            pista = self.pistas[identificador]
        else:
            identificador = self.proximo_id
            self.proximo_id += 1
            pista = {
                "centro": centro,
                "pontos": None,
                "instante": instante,
                "estados": deque(),
            }
            self.pistas[identificador] = pista

        pista["centro"] = centro
        pista["instante"] = instante
        self.usadas_no_frame.add(identificador)
        return identificador, pista["pontos"]

    def atualizar_estado(self, identificador, estado, instante):
        pista = self.pistas[identificador]
        if estado == "helmet":
            pista["estados"].clear()
            return "helmet"

        pista["estados"].append((instante, estado))
        while (
            pista["estados"]
            and instante - pista["estados"][0][0] > 0.8
        ):
            pista["estados"].popleft()

        if len(pista["estados"]) < 5:
            return "uncertain"

        votos = Counter(estado_frame for _, estado_frame in pista["estados"])
        if votos["no_helmet"] / len(pista["estados"]) >= 0.75:
            return "no_helmet"
        return "uncertain"

    def guardar_pontos(self, identificador, pontos):
        self.pistas[identificador]["pontos"] = pontos


def deve_desenhar_capacete_virtual(estado_rosto, capacete_visivel):
    return capacete_visivel and estado_rosto == "no_helmet"


def estado_candidato_capacete(contagem):
    """Prioriza qualquer deteção sem capacete para não ocultar um risco."""
    if contagem["no_helmet"]:
        return "no_helmet"
    if contagem["helmet"]:
        return "helmet"
    return "uncertain"


class EstabilizadorEstadoCapacete:
    """Exige consenso temporal antes de confirmar o estado apresentado."""

    def __init__(self):
        self.historico = deque()

    def atualizar(self, estado, instante):
        self.historico.append((instante, estado))
        while self.historico and instante - self.historico[0][0] > 0.8:
            self.historico.popleft()

        if len(self.historico) < 5:
            return "analyzing"

        votos = Counter(estado_frame for _, estado_frame in self.historico)
        estado_majoritario, numero_votos = votos.most_common(1)[0]
        if numero_votos / len(self.historico) < 0.75:
            return "confirming"
        return estado_majoritario


def desenhar_painel_estado_capacete(imagem, estado, contagem):
    """Apresenta o resultado principal e as contagens sem tapar o frame todo."""
    altura, largura = imagem.shape[:2]
    direita = min(largura - 10, 620)
    baixo = min(altura - 10, 126)
    esquerda = 10
    topo = 10

    cores = {
        "helmet": (50, 180, 50),
        "no_helmet": (40, 40, 230),
        "uncertain": (0, 165, 255),
        "confirming": (0, 190, 255),
        "analyzing": (190, 190, 190),
    }
    rotulos = {
        "helmet": "CAPACETE DETETADO",
        "no_helmet": "SEM CAPACETE",
        "uncertain": "INCONCLUSIVO",
        "confirming": "A CONFIRMAR",
        "analyzing": "A ANALISAR",
    }

    largura_painel = max(0, direita - esquerda)
    altura_painel = max(0, baixo - topo)
    camada = imagem.copy()
    cv2.rectangle(
        camada,
        (esquerda, topo),
        (direita, baixo),
        (24, 24, 24),
        -1,
    )
    cv2.addWeighted(camada, 0.78, imagem, 0.22, 0, imagem)
    cor = cores[estado]
    cv2.rectangle(
        imagem,
        (esquerda, topo),
        (esquerda + 7, baixo),
        cor,
        -1,
    )

    cv2.putText(
        imagem,
        "ESTADO DA DETECAO",
        (esquerda + 20, topo + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        imagem,
        rotulos[estado],
        (esquerda + 20, topo + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9 if largura_painel >= 380 else 0.7,
        cor,
        2,
        cv2.LINE_AA,
    )

    if sum(contagem.values()) == 0:
        detalhe = "Sem deteccoes nesta imagem"
    else:
        detalhe = (
            f"Com capacete: {contagem['helmet']}  |  "
            f"Sem capacete: {contagem['no_helmet']}  |  "
            f"Incertas: {contagem['uncertain']}"
        )
    cv2.putText(
        imagem,
        detalhe,
        (esquerda + 20, topo + altura_painel - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48 if largura_painel >= 430 else 0.38,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


# Modelo facial 3D de referência aproximado, centrado na ponta do nariz.
# Os seis índices correspondem, por ordem, ao nariz, queixo, cantos exteriores
# dos olhos e cantos da boca. As unidades são relativas, não medidas físicas.
PONTOS_MODELO_FACE = np.array(
    [
        (0.0, 0.0, 0.0),          # ponta do nariz
        (0.0, 330.0, -65.0),      # queixo
        (-225.0, -170.0, -135.0), # canto exterior do olho esquerdo
        (225.0, -170.0, -135.0),  # canto exterior do olho direito
        (-150.0, 150.0, -125.0),  # canto esquerdo da boca
        (150.0, 150.0, -125.0),   # canto direito da boca
    ],
    dtype=np.float32,
)

# No referencial local, o eixo Y cresce para baixo; o valor negativo eleva
# o capacete relativamente à pose estimada da face.
DESLOCAMENTO_VERTICAL_CAPACETE = -280.0

# Geometria 3D de baixa complexidade: contorno do casco, costura central e pala.
# Os vértices usam o mesmo referencial local do modelo facial.
PONTOS_CAPACETE = np.array(
    [
        (-360, -180, -65), (-350, -270, -100), (-285, -365, -140),
        (-180, -425, -165), (0, -445, -175), (180, -425, -165),
        (285, -365, -140), (350, -270, -100), (360, -180, -65),
        (420, -165, -20), (420, -140, -10), (-420, -140, -10),
        (-420, -165, -20),
        (0, -435, -165), (0, -300, -115), (0, -185, -65),
        (-410, -153, -18), (410, -153, -18),
    ],
    dtype=np.float32,
) + np.array((0.0, DESLOCAMENTO_VERTICAL_CAPACETE, 0.0), dtype=np.float32)


def desenhar_capacete_virtual(
    imagem, pontos_faciais, cor=(0, 200, 255), pontos_suavizados=None
):
    """Estima a pose facial e desenha o capacete projetado na imagem.

    Devolve os vértices projetados para suavização no frame seguinte ou None
    se não for possível estimar uma pose válida.
    """
    altura, largura = imagem.shape[:2]

    def ponto(indice):
        marco = pontos_faciais[indice]
        return np.array([marco.x * largura, marco.y * altura], dtype=float)

    # O rastreio é executado sobre a imagem espelhada; desfaz-se o espelho em X
    # para manter a correspondência com o referencial facial de referência.
    indices = (1, 152, 33, 263, 61, 291)
    pontos_imagem = []
    for indice in indices:
        x, y = ponto(indice)
        pontos_imagem.append((largura - 1 - x, y))
    pontos_imagem = np.array(pontos_imagem, dtype=np.float32)

    # Aproximação intrínseca sem calibração: distância focal igual à largura
    # da imagem, centro ótico no centro do frame e distorção nula.
    distancia_focal = float(largura)
    camera = np.array(
        [
            [distancia_focal, 0, largura / 2],
            [0, distancia_focal, altura / 2],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    distorcao = np.zeros((4, 1), dtype=np.float32)

    # solvePnP ajusta rotação e translação para alinhar os pontos 3D de
    # referência com os seis pontos faciais observados em 2D.
    pose_valida, rotacao, translacao = cv2.solvePnP(
        PONTOS_MODELO_FACE,
        pontos_imagem,
        camera,
        distorcao,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not pose_valida:
        return None

    projetados, _ = cv2.projectPoints(
        PONTOS_CAPACETE, rotacao, translacao, camera, distorcao
    )
    projetados = projetados.reshape(-1, 2)
    # Reespelha os vértices projetados para a mesma orientação da imagem exibida.
    projetados[:, 0] = largura - 1 - projetados[:, 0]
    if pontos_suavizados is not None:
        # Filtro exponencial: reduz jitter sem eliminar a resposta ao movimento.
        projetados = 0.65 * projetados + 0.35 * pontos_suavizados
    projetados = np.round(projetados).astype(np.int32)

    casco = projetados[:13]
    costura = projetados[13:16]
    pala = projetados[16:18]

    camada = imagem.copy()
    contorno = tuple(int(componente * 0.75) for componente in cor)
    cv2.fillPoly(camada, [casco], cor)
    cv2.addWeighted(camada, 0.65, imagem, 0.35, 0, imagem)
    cv2.polylines(imagem, [casco], True, contorno, 2)
    cv2.polylines(imagem, [costura], False, contorno, 2)
    cv2.line(imagem, tuple(pala[0]), tuple(pala[1]), contorno, 2)
    return projetados.astype(np.float32)


def main():
    modelo = YOLO("yolo26n.pt")
    modelo_capacete = YOLO(str(obter_caminho_modelo_capacete()))

    opcoes_face = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="face_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=10,
    )

    opcoes = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="gesture_recognizer.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print("Não consegui abrir a câmara.")
        return

    gesto_open_palm = GestoNoInicio("Open_Palm")
    gesto_victory = GestoNoInicio("Victory")
    estabilizador_estado = EstabilizadorEstadoCapacete()
    suavizador_capacetes = SuavizadorCapacetesVirtuais()
    capacete_visivel = False
    indice_cor_capacete = 0
    cor_capacete = CORES_CAPACETE[indice_cor_capacete][1]

    with (
        mp.tasks.vision.FaceLandmarker.create_from_options(opcoes_face) as face_landmarker,
        mp.tasks.vision.GestureRecognizer.create_from_options(opcoes) as gestos,
    ):
        while True:
            ok, frame = camara.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            # A deteção de pessoas é desenhada primeiro para manter o capacete
            # e os elementos da interface visualmente em primeiro plano.
            resultados = modelo(frame, classes=[0], conf=0.5, verbose=False)
            imagem = resultados[0].plot()
            resultado_capacete = modelo_capacete(
                frame, conf=CONFIANCA_MINIMA_CAPACETE, verbose=False
            )[0]
            deteccoes_capacete = extrair_deteccoes_capacete(
                resultado_capacete
            )

            # MediaPipe recebe RGB; os timestamps monotónicos são necessários
            # para a execução dos modelos no modo VIDEO.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            instante = time.monotonic()
            tempo_ms = int(instante * 1000)
            resultado_face = face_landmarker.detect_for_video(mp_imagem, tempo_ms)
            resultado = gestos.recognize_for_video(mp_imagem, tempo_ms)

            gesto = (
                resultado.gestures[0][0].category_name
                if resultado.gestures
                else None
            )
            open_palm_acionado = gesto_open_palm.atualizar(gesto, instante)
            victory_acionado = gesto_victory.atualizar(gesto, instante)
            if open_palm_acionado:
                capacete_visivel = not capacete_visivel
            elif victory_acionado:
                indice_cor_capacete = proxima_cor_capacete(
                    indice_cor_capacete
                )
                cor_capacete = CORES_CAPACETE[indice_cor_capacete][1]

            rostos = resultado_face.face_landmarks
            deteccoes_por_rosto = selecionar_deteccoes_por_rosto(
                rostos,
                deteccoes_capacete,
                frame.shape[1],
                frame.shape[0],
            )
            deteccoes_selecionadas = [
                deteccao
                for deteccao in deteccoes_por_rosto
                if deteccao is not None
            ]
            contagem_capacetes = desenhar_deteccoes_capacete(
                imagem, deteccoes_selecionadas
            )
            estados_por_rosto = [
                deteccao["estado"] if deteccao is not None else "uncertain"
                for deteccao in deteccoes_por_rosto
            ]
            suavizador_capacetes.iniciar_frame(instante)
            for rosto, estado_rosto in zip(rostos, estados_por_rosto):
                limites = limites_rosto(
                    rosto, frame.shape[1], frame.shape[0]
                )
                centro_rosto = (
                    (limites[0] + limites[2]) / 2,
                    (limites[1] + limites[3]) / 2,
                )
                identificador, pontos_anteriores = (
                    suavizador_capacetes.obter_pontos_anteriores(
                        centro_rosto, instante, frame.shape[1]
                    )
                )
                estado_rosto = suavizador_capacetes.atualizar_estado(
                    identificador, estado_rosto, instante
                )
                if not deve_desenhar_capacete_virtual(
                    estado_rosto, capacete_visivel
                ):
                    continue

                pontos = desenhar_capacete_virtual(
                    imagem,
                    rosto,
                    cor_capacete,
                    pontos_anteriores,
                )
                suavizador_capacetes.guardar_pontos(identificador, pontos)

            estado_capacete = estabilizador_estado.atualizar(
                estado_candidato_capacete(contagem_capacetes), instante
            )
            desenhar_painel_estado_capacete(
                imagem, estado_capacete, contagem_capacetes
            )

            if gesto == "Open_Palm":
                cv2.putText(imagem, "MAO ABERTA - ALTERNAR CAPACETE",
                            (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
            elif gesto == "Victory":
                cv2.putText(imagem, "PEACE SIGN - MUDAR COR",
                            (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)

            nome_cor = CORES_CAPACETE[indice_cor_capacete][0]
            cv2.putText(imagem, "COR CAPACETE: " + nome_cor, (10, 420),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            estado_virtual = (
                "VIRTUAL: ATIVO (SO SEM CAPACETE DETETADO)"
                if capacete_visivel
                else "VIRTUAL: DESATIVADO"
            )
            cv2.putText(imagem, estado_virtual, (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.imshow("Posto de Seguranca", imagem)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

