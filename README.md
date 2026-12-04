# CV_TF — Posto de segurança interativo

Projeto de Computação Visual 2026/27 (proposta adaptada, ainda por aprovar).
O programa combina deteção de pessoas, deteção de face e reconhecimento de
gestos numa imagem espelhada da webcam.

## Funcionalidades

- Deteção de pessoas com o modelo YOLO26n pré-treinado.
- Deteção facial com o MediaPipe Face Landmarker.
- Capacete virtual desenhado sobre a cabeça. A sua forma 2D é obtida pela
  projeção de uma geometria 3D simples, permitindo acompanhar a posição e a
  orientação estimada da cabeça: rotação lateral, inclinação e movimento para
  cima/baixo.
- Reconhecimento de gestos com o MediaPipe Gesture Recognizer:
  - `Open_Palm`: alterna a visibilidade do capacete.
  - `Victory`: alterna a cor do capacete entre amarelo e verde.
- Cada gesto gera uma ação na deteção inicial e só fica novamente ativo depois
  de deixar de ser reconhecido durante 0,25 segundos.
- A imagem é espelhada para tornar a interação com a webcam mais intuitiva.

## Como é estimada e desenhada a pose

1. O Face Landmarker fornece pontos faciais normalizados entre 0 e 1. Seis
   pontos — nariz, queixo, cantos exteriores dos olhos e cantos da boca — são
   associados a um modelo facial 3D de referência aproximado.
2. O OpenCV `solvePnP` estima a rotação e a translação da cabeça que melhor
   alinham esses pontos 3D com as posições observadas na imagem.
3. A geometria simplificada do capacete, definida no mesmo referencial local,
   é projetada para o frame com `projectPoints`. Os vértices projetados são
   suavizados entre frames para reduzir tremores.
4. O casco é preenchido com transparência e desenhado por cima da imagem da
   deteção de pessoas.

Esta abordagem acompanha a orientação da cabeça, não o movimento isolado dos
olhos. A geometria é aproximada e não é um modelo 3D completo com textura,
iluminação ou tratamento de oclusão.

### Parâmetros e limitações

- A matriz da câmara usa uma distância focal aproximada igual à largura da
  imagem, o centro do frame como centro ótico e distorção nula. Sem calibração
  específica, o alinhamento pode variar entre webcams e com a distância à
  câmara.
- O modelo facial de referência e as dimensões do capacete são aproximações.
  Para ajustar a posição vertical, alterar `DESLOCAMENTO_VERTICAL_CAPACETE`
  em `main.py` (valores mais negativos deslocam o capacete para cima no
  referencial local).
- O capacete só é desenhado quando uma face é detetada. A perda temporária da
  deteção reinicia a suavização para evitar que o capacete fique preso numa
  posição antiga.

## Requisitos

- Python e uma webcam.
- Os pacotes indicados em `requirements.txt`.
- Os dois ficheiros de modelo descritos abaixo.

## Instalação (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Modelos

- `yolo26n.pt`: descarregado automaticamente pela Ultralytics na primeira
  execução.
- `face_landmarker.task`: incluído no repositório. [Origem oficial do modelo](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
- `gesture_recognizer.task`: descarregar na [documentação do MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer),
  na secção *Models*, e colocar junto ao `main.py`.

## Execução

```powershell
.venv\Scripts\python main.py
```

Carregar em `q` para sair.
