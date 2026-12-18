# Posto de segurança interativo

## Descrição

Projeto de Computação Visual 2026/27. A aplicação analisa a imagem da webcam
para detetar pessoas e capacetes, indica o estado do equipamento de proteção e
permite controlar um capacete virtual através de gestos. Foi desenvolvida em
Python com YOLO26n, MediaPipe e OpenCV.

## Instalação

No Windows, com Python instalado, executar na pasta do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Utilização

Iniciar a aplicação:

```powershell
.\.venv\Scripts\python.exe main.py
```

A aplicação utiliza a câmara 0. `Open_Palm` alterna a visualização dos
capacetes virtuais elegíveis e `Victory` muda a sua cor. Carregar em `q` na
janela do vídeo para sair. Na primeira execução, poderá ser necessária ligação
à internet para descarregar modelos.

## Utilização de IA

Foi utilizada IA como apoio à preparação e revisão da proposta e à
redação/revisão deste README e do relatório técnico
(`Relatorio_Tecnico_Posto_Seguranca_Interativo.md`).
