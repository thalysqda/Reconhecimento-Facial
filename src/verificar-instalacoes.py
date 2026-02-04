import sys

def verificar():
    print("--- Verificação de Ambiente de Desenvolvimento ---\n")
    
    erros = 0
    
    # 1. Verificar Versão do Python
    print(f"[PYTHON] Versão instalada: {sys.version.split()[0]}")

    # 2. Verificar OpenCV
    try:
        import cv2
        print(f"[OPENCV] Instalado. Versão: {cv2.__version__}")
        
        # Verificar se o módulo 'face' (do opencv-contrib) está disponível
        try:
            reconhecedor = cv2.face.LBPHFaceRecognizer_create()
            print("[OPENCV-CONTRIB] Módulo 'face' detetado com sucesso (Essencial para o LBPH).")
        except AttributeError:
            print("[ERRO] OpenCV instalado, mas falta o pacote 'opencv-contrib-python'.")
            print("       Execute: pip install opencv-contrib-python")
            erros += 1
    except ImportError:
        print("[ERRO] OpenCV não encontrado.")
        print("       Execute: pip install opencv-python opencv-contrib-python")
        erros += 1

    # 3. Verificar NumPy
    try:
        import numpy as np
        print(f"[NUMPY] Instalado. Versão: {np.__version__}")
    except ImportError:
        print("[ERRO] NumPy não encontrado.")
        print("       Execute: pip install numpy")
        erros += 1

    # 4. Verificar Ficheiro XML do Haar Cascade
    caminho_xml = 'haarcascade/haarcascade_frontalface_default.xml'
    import os
    if os.path.exists(caminho_xml):
        print(f"[XML] Ficheiro detetado em: {caminho_xml}")
    else:
        print(f"[AVISO] Ficheiro XML não encontrado em: {caminho_xml}")
        print("        Certifique-se de descarregar o ficheiro e colocá-lo na pasta 'haarcascade'.")
        erros += 1

    print("\n------------------------------------------------")
    if erros == 0:
        print("TUDO PRONTO! Pode executar o script de captura.")
    else:
        print(f"ATENÇÃO: Foram encontrados {erros} problemas que podem impedir a execução.")

if __name__ == "__main__":
    verificar()