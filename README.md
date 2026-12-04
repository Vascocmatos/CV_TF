# CV_TF
# Posto de segurança interativo

Projeto de Computação Visual 2026/27 (proposta adaptada, ainda por aprovar).

## Estado atual
- Deteção de pessoas na webcam (YOLO26n pré-treinado).
- Face Landmarker deteta uma face e estima a pose da cabeça com pontos faciais.
  O capacete 2D é desenhado com projeção de uma forma 3D simples para acompanhar
  movimentos laterais, inclinação e rotação da cabeça para cima/baixo.
- O desenho é suavizado entre frames para reduzir tremores. A pose depende de
  uma aproximação da distância focal da webcam, por isso o alinhamento pode
  variar com a câmara e com a distância à mesma. Segue a orientação da cabeça,
  não o movimento isolado dos olhos.
- O gesto Open_Palm alterna a visibilidade do capacete assim que é reconhecido.
  O gesto Victory também muda a cor do capacete entre amarelo e verde assim que
  é reconhecido. Cada gesto só volta a atuar depois de deixar de ser reconhecido
  durante 0,25 segundos.
- A imagem da webcam é espelhada para tornar a interação mais intuitiva.

## Instalação (Windows)
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Modelos
- `yolo26n.pt`: descarregado automaticamente pela Ultralytics.
- `face_landmarker.task`: modelo do Face Landmarker incluído no repositório
  ([origem oficial](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)).
- `gesture_recognizer.task`: descarregar em
  https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer
  (secção Models) e colocar junto do `main.py`.

## Utilização
```
.venv\Scripts\python main.py
```
Carregar em `q` para sair.
