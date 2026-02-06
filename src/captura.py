import cv2
import os
import sys

def iniciar_captura():
    # 1. Configuração de caminhos
    caminho_xml = 'haarcascade/haarcascade_frontalface_default.xml'
    diretorio_dataset = 'dataset'

    if not os.path.exists(diretorio_dataset):
        os.makedirs(diretorio_dataset)

    # 2. Inicialização do Detector e da Câmara
    if not os.path.exists(caminho_xml):
        print(f"[ERRO] Ficheiro XML não encontrado em {caminho_xml}")
        return

    classificador = cv2.CascadeClassifier(caminho_xml)
    
    # Tentativa de abrir a câmera com CAP_DSHOW para evitar lentidão no Windows
    print("[INFO] Acedendo à câmara... Por favor, aguarde.")
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) 
    
    # Verifica se a câmera abriu com sucesso
    if not camera.isOpened():
        print("[ERRO] Não foi possível abrir a webcam.")
        print("[DICA] Verifique se outra aplicação (Teams, Zoom, Browser) está a usar a câmara.")
        return

    # 3. Identificação do Utilizador
    print("\n" + "="*45)
    print("SISTEMA DE CADASTRO BIOMÉTRICO - IFMA")
    print("="*45)
    
    try:
        id_usuario = input("Introduza o ID numérico do aluno (ex: 1): ")
    except EOFError:
        return
    
    amostra = 1
    numero_max_amostras = 30 
    largura, altura = 220, 220 

    print(f"\n[INFO] A iniciar captura de {numero_max_amostras} fotos para o ID {id_usuario}...")
    print("[DICA] Olhe para a câmara e pressione 'S' para capturar cada foto.")
    print("[DICA] Pressione 'Q' para sair a qualquer momento.")

    while True:
        sucesso, frame = camera.read()
        if not sucesso:
            print("[ERRO] Falha ao capturar imagem da câmara.")
            break

        frame_cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces_detetadas = classificador.detectMultiScale(
            frame_cinza, 
            scaleFactor=1.3, 
            minNeighbors=5, 
            minSize=(100, 100)
        )

        for (x, y, l, a) in faces_detetadas:
            cv2.rectangle(frame, (x, y), (x + l, y + a), (255, 0, 0), 2)
            cv2.putText(frame, f"Foto {amostra}/{numero_max_amostras}", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            if cv2.waitKey(1) & 0xFF == ord('s'):
                face_redimensionada = cv2.resize(frame_cinza[y:y + a, x:x + l], (largura, altura))
                nome_arquivo = f"{diretorio_dataset}/User.{id_usuario}.{amostra}.jpg"
                cv2.imwrite(nome_arquivo, face_redimensionada)
                
                print(f"   [+] Foto {amostra} capturada!")
                amostra += 1

        cv2.imshow("Cadastro de Acesso - IFMA", frame)

        if (cv2.waitKey(1) & 0xFF == ord('q')) or (amostra > numero_max_amostras):
            break

    print("\n" + "="*45)
    print(f"PROCESSO CONCLUÍDO: {amostra - 1} fotos guardadas em '{diretorio_dataset}'.")
    print("="*45)
    
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    iniciar_captura()