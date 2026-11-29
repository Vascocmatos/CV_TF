# CV_TF
# Posto de segurança interativo

Projeto de Computação Visual 2026/27 (proposta adaptada, ainda por aprovar).

## Estado atual
- Deteção de pessoas na webcam (YOLO26n pré-treinado)
- Reconhecimento da mão aberta, com aviso no ecrã (MediaPipe)

## Instalação (Windows)
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Modelos
- `yolo26n.pt`: descarregado automaticamente pela Ultralytics.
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