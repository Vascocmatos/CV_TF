import time

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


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
DESLOCAMENTO_VERTICAL_CAPACETE = -80.0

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

    opcoes_face = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="face_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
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
    capacete_visivel = True
    cor_capacete = (0, 200, 255)
    pontos_capacete_suavizados = None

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
                cor_capacete = (
                    (0, 255, 0)
                    if cor_capacete == (0, 200, 255)
                    else (0, 200, 255)
                )

            if capacete_visivel and resultado_face.face_landmarks:
                pontos_capacete_suavizados = desenhar_capacete_virtual(
                    imagem,
                    resultado_face.face_landmarks[0],
                    cor_capacete,
                    pontos_capacete_suavizados,
                )
            else:
                pontos_capacete_suavizados = None

            if gesto == "Open_Palm":
                cv2.putText(imagem, "MAO ABERTA - ALTERNAR CAPACETE",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
            elif gesto == "Victory":
                cv2.putText(imagem, "PEACE SIGN - MUDAR COR",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
            nome_cor = "VERDE" if cor_capacete == (0, 255, 0) else "AMARELO"
            cv2.putText(imagem, "COR CAPACETE: " + nome_cor, (10, 420),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            estado_capacete = (
                "CAPACETE VIRTUAL: VISIVEL"
                if capacete_visivel
                else "CAPACETE VIRTUAL: OCULTO"
            )
            cv2.putText(imagem, estado_capacete, (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.imshow("Posto de Seguranca", imagem)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

