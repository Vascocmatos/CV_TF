# Posto de segurança interativo: deteção de capacetes e interação por gestos

**Vasco Carvalho de Matos · a85234**  
Computação Visual 2026/27 · Docente: Ricardo Jorge Martins da Veiga

## Resumo

Este trabalho implementa um protótipo de posto de segurança que analisa vídeo de webcam, deteta pessoas e capacetes, apresenta o estado de utilização de equipamento de proteção individual (EPI) e permite controlar um capacete virtual por gestos. A aplicação integra YOLO26n, MediaPipe Face Landmarker e Gesture Recognizer e OpenCV. Um modelo YOLO26n foi ajustado durante 50 épocas ao conjunto Hard Hat, com 280 imagens de treino, 80 de validação e 40 de teste. No teste reservado (40 imagens e 228 instâncias anotadas), obteve precisão de 0,907, recall de 0,471, mAP@0,5 de 0,530 e mAP@0,5:0,95 de 0,296. Foram também aprovados 18 testes unitários de lógica. O protótipo concretiza os objetivos funcionais centrais e inclui a deteção real de capacetes planeada para a segunda milestone. Contudo, o recall e a ausência de uma avaliação sistemática em condições reais limitam as conclusões: trata-se de uma demonstração académica, não de um sistema de segurança certificado.

**Palavras-chave:** visão por computador; YOLO26n; capacete; MediaPipe; realidade aumentada; gestos.

## 1. Introdução

O projeto «Posto de Segurança Interativo» propõe uma interface visual para apoiar a verificação de capacetes à entrada de zonas de trabalho. A proposta inicial organiza o desenvolvimento em duas milestones: um produto mínimo viável (MVP), com vídeo, deteção de pessoas e face, objeto virtual e gestos; e uma segunda fase, com classificação de capacete real, estados inconclusivos e associação das deteções à cabeça [1].

O objetivo deste relatório é descrever o processo de desenvolvimento, os métodos e os resultados observáveis no código, nos testes e nos artefactos de treino, comparando o sistema desenvolvido com o plano inicial. A aplicação foi construída em Python e integra captura de vídeo, deteção de objetos, localização facial, reconhecimento de gestos e desenho de elementos gráficos sobre os frames.

## 2. Materiais e métodos

### 2.1. Arquitetura e fluxo de processamento

Cada frame capturado pela webcam é espelhado e processado por dois detetores YOLO26n: um modelo pré-treinado para localizar pessoas e um modelo ajustado ao conjunto do projeto para detetar as classes `head`, `helmet` e `person`. A classe `person` do modelo PPE é descartada na classificação de capacetes, uma vez que a aplicação já usa o detetor pré-treinado para localizar pessoas.

Em paralelo, o MediaPipe Face Landmarker localiza até dez faces, e o Gesture Recognizer identifica os gestos `Open_Palm` e `Victory`. O OpenCV apresenta as caixas e os rótulos, o estado geral da deteção, as instruções de interação e, quando aplicável, o capacete virtual.

### 2.2. Dados e treino do modelo

Foi utilizado o conjunto Hard Hat, versão 1, disponibilizado no Roboflow Universe sob licença CC BY 4.0 [2]. A cópia incluída no projeto contém 400 imagens, distribuídas em 280 imagens de treino, 80 de validação e 40 de teste. As classes são `head`, `helmet` e `person`.

O ficheiro de configuração do treino regista a utilização de pesos pré-treinados YOLO26n, 50 épocas, resolução de 640 píxeis, batch de 16, execução em CPU e seed 0. A avaliação quantitativa apresentada neste relatório foi feita no split de teste reservado, não nos dados de treino ou validação.

### 2.3. Associação e classificação

As caixas do modelo PPE são associadas geometricamente às regiões da cabeça inferidas a partir dos marcos faciais. Uma deteção pode ser atribuída a apenas uma face. Se houver várias caixas candidatas para a mesma face, é selecionada a de maior confiança.

O limiar mínimo de inferência é 0,10. Deteções com score inferior a 0,55 são apresentadas como incertas. Se não existir uma deteção, o sistema não conclui que a pessoa está sem capacete: apresenta um estado inconclusivo. O estado geral é estabilizado numa janela de 0,8 segundos, exigindo pelo menos cinco observações e consenso de 75%. A mesma regra temporal é aplicada por face ao capacete virtual. A deteção de um capacete real remove o objeto virtual imediatamente.

### 2.4. Capacete virtual e interação por gestos

Para estimar a orientação da cabeça, seis marcos faciais são alinhados com um modelo facial 3D aproximado através de `solvePnP`, e os vértices do capacete são projetados na imagem com `projectPoints` [5]. A câmara é aproximada por uma distância focal igual à largura do frame, centro ótico no centro da imagem e distorção nula. Os vértices projetados são suavizados entre frames para reduzir tremores.

O gesto `Open_Palm` alterna a visibilidade do capacete virtual; `Victory` percorre as cores amarela, verde e azul. Cada gesto só desencadeia uma ação no início do reconhecimento e volta a ficar ativo após deixar de ser reconhecido durante 0,25 segundos. O objeto começa oculto e só é desenhado sobre uma face cujo estado sem capacete tenha sido confirmado.

## 3. Resultados e discussão

### 3.1. Avaliação quantitativa

O checkpoint `best.pt` foi avaliado no conjunto de teste através do Ultralytics, em CPU e com resolução de 640 píxeis. O conjunto contém 40 imagens e 228 instâncias anotadas.

| Métrica no teste | Resultado |
|---|---:|
| Precisão | 0,907 |
| Recall | 0,471 |
| mAP@0,5 | 0,530 |
| mAP@0,5:0,95 | 0,296 |

O mAP@0,5 por classe foi 0,376 para `head`, 0,512 para `helmet` e 0,001 para `person`. O resultado baixo da classe `person` não afeta diretamente a classificação PPE integrada, porque essa classe é ignorada por esse componente e a deteção de pessoas é feita por outro modelo. O tempo de inferência registado pelo Ultralytics foi aproximadamente 53 ms por imagem; este valor não inclui os restantes componentes da aplicação nem representa uma medição da taxa de frames total.

O recall de 0,471 indica que o modelo não detetou uma parte significativa das instâncias anotadas no conjunto de teste. A precisão elevada não elimina o risco de falsos negativos, pelo que o sistema não deve ser utilizado para decidir se alguém pode ou não entrar numa zona de trabalho.

### 3.2. Testes de software

A suíte `unittest` executou 18 testes com sucesso. Estes cobrem a interpretação dos rótulos dos modelos, a classificação de estados incertos, a estabilização temporal, a associação e seleção de deteções por face, a separação da suavização entre rostos, os ciclos de gesto e cor e a validação SHA-256 do modelo de fallback.

Estes testes verificam componentes lógicos com entradas simuladas. Não medem a precisão do sistema em vídeo real, nem substituem ensaios da aplicação com diferentes distâncias, iluminações, inclinações da cabeça ou oclusões.

### 3.3. Comparação com a proposta

- **MVP planeado:** vídeo, deteção de pessoas e face, capacete virtual e dois gestos. **Desenvolvido:** estas funcionalidades foram integradas; os gestos são acionados uma vez por reconhecimento contínuo e o capacete virtual admite três cores.
- **Segunda milestone planeada:** deteção de capacetes e cabeças reais, associação à pessoa e estados «com capacete», «sem capacete» e «inconclusivo». **Desenvolvido:** o modelo ajustado, a associação geométrica, a seleção da deteção mais confiante, os limiares e a estabilização temporal implementam estes objetivos.
- **Comportamento do objeto virtual:** a proposta previa inicialmente uma sobreposição demonstrativa. Na versão desenvolvida, o capacete virtual só é elegível para rostos confirmados sem capacete, evitando sobrepor-se a um capacete real ou a uma deteção incerta.
- **Avaliação planeada:** a proposta previa ensaios com várias distâncias, condições de iluminação, inclinações e oclusões, bem como métricas em dados de teste. **Desenvolvido:** existe uma avaliação quantitativa no split de teste e testes unitários; não foi encontrado registo de ensaios controlados da aplicação em webcam nas condições previstas.
- **Extensões exploratórias:** outras classes de EPI, poses corporais, gestos adicionais e outros objetos virtuais não foram implementados. Foram acrescentados, em contrapartida, a gestão explícita da incerteza, a suavização por face e a validação do hash do modelo de fallback.

Os resultados devem ser interpretados com cautela: o conjunto de teste tem dimensão limitada e as condições capturadas podem não representar o ambiente de utilização. A associação por proximidade e a calibração aproximada da câmara podem falhar com pessoas muito próximas, oclusões e ângulos ou iluminação diferentes. Também não foram medidos a latência total do pipeline, os frames por segundo end-to-end nem o desempenho quantitativo do reconhecimento de gestos.

## 4. Conclusão

Foi implementado um protótipo que integra deteção de pessoas e capacetes, localização facial, sobreposição virtual orientada pela pose e controlo por gestos. O trabalho avançou do MVP previsto e concretizou a principal funcionalidade da segunda milestone: a deteção de capacetes reais e a apresentação de estados associados à face.

A avaliação no conjunto de teste e os 18 testes unitários fornecem evidência inicial sobre o modelo e sobre componentes da lógica, mas não demonstram aptidão para utilização operacional. Como trabalho futuro, recomenda-se aumentar e diversificar os dados anotados, melhorar o recall, avaliar erros por classe numa amostra maior, testar em vídeo real com condições controladas e medir o desempenho completo da aplicação. Até essa validação, o sistema deve permanecer uma demonstração académica e não substituir equipamento ou procedimentos certificados.

## Referências

1. Matos, V. C. (2026). *Proposta de projeto: Posto de Segurança Interativo — Verificação de Capacete com Realidade Aumentada e Controlo por Gestos*. Computação Visual 2026/27.
2. Roboflow Universe. *Hard Hat*, versão 1, dataset YOLOv8. Licença CC BY 4.0. https://universe.roboflow.com/yolo-cboy5/hard-hat-qntwz/dataset/1
3. Ultralytics. *YOLO26: documentação de modelos e treino*. https://docs.ultralytics.com/models/yolo26/
4. Google AI Edge. *MediaPipe Face Landmarker e Gesture Recognizer*. https://ai.google.dev/edge/mediapipe/solutions/vision/
5. OpenCV. *calib3d: solvePnP e projectPoints*. https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

**Fontes dos resultados de implementação:** `main.py`, `README.md`, `tests/test_helmet_detection.py`, `runs/detect/runs/detect/hard_hat_v1/results.csv` e `args.yaml`.
