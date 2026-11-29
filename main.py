import cv2  # OpenCV

def main():
    camara = cv2.VideoCapture(0)  # 0 = primeira câmara

    if not camara.isOpened():
        print("Não consegui abrir a câmara.")
        return

    while True:  # repete para cada fotograma
        ok, frame = camara.read()  # lê uma imagem
        if not ok:
            break

        cv2.imshow("Posto de Seguranca", frame)  # mostra-a

        if cv2.waitKey(1) & 0xFF == ord("q"):  # "q" para sair
            break

    camara.release()  # liberta a câmara
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()  # o programa começa aqui