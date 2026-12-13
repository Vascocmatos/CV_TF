# CV_TF — Posto de segurança interativo

Projeto de Computação Visual 2026/27 (proposta adaptada, ainda por aprovar).
O programa combina deteção de pessoas, deteção de face e reconhecimento de
gestos numa imagem espelhada da webcam.

## Funcionalidades

- Deteção de pessoas com o modelo YOLO26n pré-treinado.
- Deteção de regiões com capacete e sem capacete com um modelo YOLOv8n
  pré-treinado.
- Deteção facial com o MediaPipe Face Landmarker.
- Capacete virtual opcional desenhado sobre a cabeça. Só aparece em rostos
  associados a uma deteção fiável de “sem capacete”; é ocultado para deteções
  “com capacete” e quando o resultado é incerto.
- Deteção de até dez rostos na imagem, com capacetes virtuais e suavização
  independentes para cada pessoa.
- Reconhecimento de gestos com o MediaPipe Gesture Recognizer:
  - `Open_Palm`: alterna a visibilidade dos capacetes virtuais elegíveis.
  - `Victory`: alterna a cor dos capacetes virtuais entre amarelo, verde e azul.
- Cada gesto gera uma ação na deteção inicial e só fica novamente ativo depois
  de deixar de ser reconhecido durante 0,25 segundos.
- A imagem é espelhada para tornar a interação com a webcam mais intuitiva.
- O capacete virtual inicia oculto para não tapar o capacete real detetado.
  Os gestos controlam todos os capacetes virtuais elegíveis em conjunto.

O detetor classifica as regiões como `With Helmet` ou `Without Helmet`, que
são apresentadas como “COM CAPACETE” e “SEM CAPACETE”. Não existe uma classe
independente para a cabeça. A contagem apresentada é de deteções, não uma
garantia de que todas as pessoas foram encontradas ou classificadas.
Deteções com score inferior a 0,55 são assinaladas a laranja como “INCERTO”;
o score é a confiança do modelo e não uma probabilidade calibrada. Se não
houver deteções, o estado geral também aparece como “INCERTO”, nunca como
“SEM CAPACETE”.
O painel principal só confirma um estado quando pelo menos 75% das observações
dos últimos 0,8 segundos concordam. Durante mudanças ou resultados instáveis,
mostra “A CONFIRMAR”; deteções simultâneas com e sem capacete dão prioridade
ao aviso “SEM CAPACETE”.

## Como é estimada e desenhada a pose

1. O Face Landmarker fornece pontos faciais normalizados entre 0 e 1. Seis
   pontos — nariz, queixo, cantos exteriores dos olhos e cantos da boca — são
   associados a um modelo facial 3D de referência aproximado.
2. O OpenCV `solvePnP` estima a rotação e a translação da cabeça que melhor
   alinham esses pontos 3D com as posições observadas na imagem.
3. A geometria simplificada do capacete, definida no mesmo referencial local,
   é projetada para o frame com `projectPoints`. Os vértices projetados são
   suavizados entre frames para reduzir tremores.
4. O casco virtual é preenchido com transparência e desenhado por cima da
   imagem da deteção de pessoas quando está visível.
5. A deteção de capacete é associada ao rosto mais próximo. O capacete virtual
   só é desenhado quando esse rosto é classificado como “sem capacete”; estados
   “com capacete” ou incertos nunca recebem o capacete virtual.
   A deteção “sem capacete” tem de se manter em pelo menos 75% das observações
   do rosto nos últimos 0,8 segundos; uma deteção “com capacete” remove o
   capacete virtual imediatamente.

Em paralelo, um segundo modelo YOLO classifica regiões como `With Helmet` ou
`Without Helmet` e desenha uma caixa verde ou vermelha, respetivamente.
Deteções acima do limiar mínimo de 0,10 mas abaixo de 0,55 são desenhadas a
laranja como incertas. O peso do modelo é descarregado automaticamente na
primeira execução e o seu SHA-256 é validado antes de ser carregado.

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
- O modelo de capacete é um modelo pré-treinado externo e pode falhar com
  ângulos, iluminação ou tipos de capacete diferentes dos dados de treino.
  A ausência de uma deteção não prova que uma pessoa esteja sem capacete. Esta
  funcionalidade é uma demonstração e não deve ser usada como sistema de
  segurança certificado.
- A associação entre caixas de capacete e rostos é geométrica e pode falhar
  quando as pessoas estão muito próximas, parcialmente tapadas ou fora do
  enquadramento.
- Melhorar a precisão do modelo para a webcam e o ambiente específicos exige
  exemplos representativos anotados e uma avaliação; os limiares apenas
  controlam quando a aplicação apresenta uma deteção como incerta.

## Requisitos

- Python e uma webcam.
- Os pacotes indicados em `requirements.txt`.
- Os ficheiros de modelo descritos abaixo. É necessária uma ligação à internet
  na primeira execução para descarregar os pesos de capacete.

## Instalação (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Modelos

- `yolo26n.pt`: descarregado automaticamente pela Ultralytics na primeira
  execução.
- O modelo de capacete `iam-tsr/yolov8n-helmet-detection` é descarregado
  automaticamente para `weights/helmet_detector.pt` na primeira execução.
  O modelo disponibiliza as classes `With Helmet` e `Without Helmet` e está
  publicado com licença MIT no
  [Hugging Face](https://huggingface.co/iam-tsr/yolov8n-helmet-detection).
  Os pesos são obtidos de uma revisão fixa e validados por SHA-256.
- `face_landmarker.task`: incluído no repositório. [Origem oficial do modelo](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
- `gesture_recognizer.task`: descarregar na [documentação do MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer),
  na secção *Models*, e colocar junto ao `main.py`.

## Execução

```powershell
.venv\Scripts\python main.py
```

Carregar em `q` para sair.
