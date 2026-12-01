# CV_TF
# Posto de segurança interativo

Projeto de Computação Visual 2026/27 (proposta adaptada, ainda por aprovar).

## Estado atual
- Deteção de pessoas na webcam (YOLO26n pré-treinado).
- Face Landmarker deteta uma face e posiciona sobre ela um capacete virtual 2D
  aproximado, seguindo a inclinação da cabeça.
- Manter a mão aberta durante 0,6 segundos alterna a visibilidade do capacete.
  Só volta a alternar depois de a mão deixar de ser reconhecida.
- Manter o gesto de vitória durante 0,6 segundos alterna a cor do capacete
  entre amarelo e verde; também é necessário deixar de ser reconhecido antes
  de voltar a mudar a cor.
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

## Uso de IA
Usei o Claude (Anthropic) para: orientação sobre as tecnologias, adaptação da ideia
da proposta, código do `main.py`, comandos e
`.gitignore