import time

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


class GestoNoInicio:
    def __init__(self, nome_gesto, tempo_liberacao=0.25):
        self.nome_gesto = nome_gesto
        self.tempo_liberacao = tempo_liberacao
        self.ativo = False
        self.inicio_liberacao = None

    def atualizar(self, gesto, instante):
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


def desenhar_capacete_virtual(imagem, pontos_faciais, cor=(0, 200, 255)):
    altura, largura = imagem.shape[:2]

    def ponto(indice):
        marco = pontos_faciais[indice]
        return np.array([marco.x * largura, marco.y * altura], dtype=float)

    temporal_esquerda = ponto(127)
    temporal_direita = ponto(356)
    vetor = temporal_direita - temporal_esquerda
    largura_cabeca = np.linalg.norm(vetor)
    if largura_cabeca < 1:
        return

    eixo = vetor / largura_cabeca
    if eixo[0] < 0:
        eixo = -eixo
    cima = np.array([eixo[1], -eixo[0]])
    centro = ponto(10) - cima * largura_cabeca * 0.04

    forma = [
        (-0.56, -0.06), (-0.54, 0.14), (-0.38, 0.31),
        (0.0, 0.37), (0.38, 0.31), (0.54, 0.14),
        (0.56, -0.06), (0.76, -0.11), (0.76, -0.18),
        (-0.76, -0.18), (-0.76, -0.11),
    ]
    poligono = np.array([
        np.round(centro + eixo * x * largura_cabeca
                 + cima * y * largura_cabeca).astype(int)
        for x, y in forma
    ])

    camada = imagem.copy()
    contorno = tuple(int(componente * 0.75) for componente in cor)
    cv2.fillPoly(camada, [poligono], cor)
    cv2.addWeighted(camada, 0.65, imagem, 0.35, 0, imagem)
    cv2.polylines(imagem, [poligono], True, contorno, 2)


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

    with (
        mp.tasks.vision.FaceLandmarker.create_from_options(opcoes_face) as face_landmarker,
        mp.tasks.vision.GestureRecognizer.create_from_options(opcoes) as gestos,
    ):
        while True:
            ok, frame = camara.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            # Pessoas (YOLO)
            resultados = modelo(frame, classes=[0], conf=0.5, verbose=False)
            imagem = resultados[0].plot()

            # Gestos (MediaPipe), sobre a imagem original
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
                desenhar_capacete_virtual(
                    imagem, resultado_face.face_landmarks[0], cor_capacete
                )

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

