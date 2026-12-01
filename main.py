import time

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


class AlternadorCapacete:
    def __init__(self, tempo_espera=0.6):
        self.visivel = True
        self.tempo_espera = tempo_espera
        self.inicio_mao_aberta = None
        self.acionado = False

    def atualizar(self, gesto, instante):
        if gesto != "Open_Palm":
            self.inicio_mao_aberta = None
            self.acionado = False
        elif self.inicio_mao_aberta is None:
            self.inicio_mao_aberta = instante
        elif (
            not self.acionado
            and instante - self.inicio_mao_aberta >= self.tempo_espera
        ):
            self.visivel = not self.visivel
            self.acionado = True

        return self.visivel


def desenhar_capacete_virtual(imagem, pontos_faciais):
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
    cv2.fillPoly(camada, [poligono], (0, 200, 255))
    cv2.addWeighted(camada, 0.65, imagem, 0.35, 0, imagem)
    cv2.polylines(imagem, [poligono], True, (0, 140, 220), 2)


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

    alternador_capacete = AlternadorCapacete()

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
            capacete_visivel = alternador_capacete.atualizar(gesto, instante)

            if capacete_visivel and resultado_face.face_landmarks:
                desenhar_capacete_virtual(
                    imagem, resultado_face.face_landmarks[0]
                )

            if gesto == "Open_Palm":
                cv2.putText(imagem, "MAO ABERTA - MANTER PARA ALTERNAR",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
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

