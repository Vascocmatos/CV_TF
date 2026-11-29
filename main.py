import cv2  # OpenCV
from ultralytics import YOLO  # YOLOv8



def main():
    modelo = YOLO("yolo26n.pt")  # carrega o modelo
    camara = cv2.VideoCapture(0)  # 0 = primeira câmara

    if not camara.isOpened():
        print("Não consegui abrir a câmara.")
        return

    while True:  # repete para cada fotograma
        ok, frame = camara.read()  # lê uma imagem
        if not ok:
            break

        resultados = modelo(frame, classes=[0], conf=0.5, verbose=False)
        imagem = resultados[0].plot()  # cópia com as caixas desenhadas
        cv2.imshow("Posto de Seguranca", imagem)

        if cv2.waitKey(1) & 0xFF == ord("q"):  # "q" para sair
            break

    camara.release()  # liberta a câmara
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()  # o programa começa aqui