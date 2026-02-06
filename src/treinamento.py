import cv2
import os
import numpy as np
from PIL import Image

def treinar_modelo():
    # 1. Configurações de caminhos
    diretorio_dataset = 'dataset'
    diretorio_trainer = 'trainer'
    arquivo_modelo = 'trainer/treinamento.yml'

    # Garante que a pasta trainer existe para salvar o resultado
    if not os.path.exists(diretorio_trainer):
        os.makedirs(diretorio_trainer)

    # 2. Inicialização do Reconhecedor LBPH
    # Este é o "cérebro" do seu TCC
    print("[INFO] Inicializando o algoritmo LBPH...")
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    
    # Detector facial auxiliar para garantir que estamos lendo apenas o rosto nas fotos
    detector = cv2.CascadeClassifier("haarcascade/haarcascade_frontalface_default.xml")

    # 3. Função para processar as fotos e extrair os IDs
    def obter_dados_treinamento(caminho):
        # Lista todos os caminhos das imagens na pasta dataset
        caminhos_imagens = [os.path.join(caminho, f) for f in os.listdir(caminho) if f.endswith('.jpg')]
        amostras_face = []
        ids = []

        for caminho_imagem in caminhos_imagens:
            # Converte a imagem para escala de cinza usando a biblioteca PIL
            imagem_pil = Image.open(caminho_imagem).convert('L') 
            imagem_np = np.array(imagem_pil, 'uint8')

            # Extrai o ID do nome do arquivo (User.ID.Amostra.jpg)
            # Ex: De 'dataset/User.1.15.jpg' ele pega o número 1
            id_usuario = int(os.path.split(caminho_imagem)[-1].split(".")[1])

            # Detecta o rosto na imagem salva (apenas por segurança)
            faces = detector.detectMultiScale(imagem_np)

            for (x, y, l, a) in faces:
                amostras_face.append(imagem_np[y:y+a, x:x+l])
                ids.append(id_usuario)

        return amostras_face, ids

    print(f"[INFO] Lendo fotos da pasta '{diretorio_dataset}'...")
    faces, ids = obter_dados_treinamento(diretorio_dataset)

    # 4. Execução do Treinamento
    if len(faces) > 0:
        print(f"[INFO] Treinando o modelo para {len(np.unique(ids))} usuário(s). Aguarde...")
        reconhecedor.train(faces, np.array(ids))

        # 5. Exportação da Inteligência
        reconhecedor.write(arquivo_modelo)
        print(f"\n[SUCESSO] Modelo gerado e salvo em: {arquivo_modelo}")
        print(f"[INFO] Total de {len(faces)} amostras processadas.")
    else:
        print("[ERRO] Nenhuma imagem válida encontrada para treinamento.")

if __name__ == "__main__":
    treinar_modelo()
    