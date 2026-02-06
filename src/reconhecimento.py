import cv2
import os
import csv
from datetime import datetime

# --- CONFIGURAÇÃO DE NOMES ---
# No TCC, podes explicar que isto simula uma consulta a uma base de dados externa
NOMES_USUARIOS = {
    1: "Thalys - Aluno",
    2: "Professor - Orientador",
    # Adiciona mais IDs conforme o cadastro no captura.py
}

def registrar_log(id_usuario, confianca):
    """Guarda o acesso num ficheiro CSV para auditoria do laboratório."""
    diretorio_logs = 'logs'
    arquivo_csv = 'logs/historico_acessos.csv'
    
    if not os.path.exists(diretorio_logs):
        os.makedirs(diretorio_logs)
        
    arquivo_novo = not os.path.exists(arquivo_csv)
    
    agora = datetime.now()
    data = agora.strftime('%d/%m/%Y')
    hora = agora.strftime('%H:%M:%S')
    
    # Busca o nome no dicionário, se não encontrar usa 'Desconhecido'
    nome = NOMES_USUARIOS.get(id_usuario, f"ID {id_usuario}")
    
    try:
        with open(arquivo_csv, mode='a', newline='', encoding='utf-8') as f:
            escritor = csv.writer(f)
            if arquivo_novo:
                escritor.writerow(['Data', 'Hora', 'Nome_Usuario', 'ID', 'Confianca_LBPH'])
            escritor.writerow([data, hora, nome, id_usuario, round(confianca, 2)])
        return True
    except PermissionError:
        print(f"[ERRO] Não foi possível salvar o log. O arquivo '{arquivo_csv}' está aberto no Excel ou em outro programa.")
        print("       Feche o arquivo e tente novamente para registrar este acesso.")
        return False

def iniciar_reconhecimento():
    # 1. Definição de caminhos
    caminho_xml = 'haarcascade/haarcascade_frontalface_default.xml'
    caminho_modelo = 'trainer/treinamento.yml'

    if not os.path.exists(caminho_modelo):
        print("[ERRO] Ficheiro de treino não encontrado em 'trainer/treinamento.yml'.")
        return

    # 2. Carregamento dos Motores de Inteligência
    detector_facial = cv2.CascadeClassifier(caminho_xml)
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    reconhecedor.read(caminho_modelo)

    # 3. Inicialização da Câmara
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    
    # Variáveis de controlo para evitar logs duplicados excessivos
    ultimo_id_registrado = -1
    tempo_ultimo_log = datetime.now()

    print("\n" + "="*45)
    print("SISTEMA DE CONTROLO DE ACESSO IFMA - ATIVO")
    print("="*45)
    print("[INFO] Sistema pronto para monitorizar o laboratório.")

    while True:
        sucesso, frame = camera.read()
        if not sucesso:
            break

        frame_cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Deteção facial otimizada
        faces_detetadas = detector_facial.detectMultiScale(
            frame_cinza, 
            scaleFactor=1.2, 
            minNeighbors=5, 
            minSize=(100, 100)
        )

        for (x, y, l, a) in faces_detetadas:
            rosto_analisado = cv2.resize(frame_cinza[y:y+a, x:x+l], (220, 220))
            id_usuario, confianca = reconhecedor.predict(rosto_analisado)

            # Lógica de Decisão Baseada no Threshold (Limiar)
            if confianca < 55:
                nome_exibicao = NOMES_USUARIOS.get(id_usuario, f"ID: {id_usuario}")
                cor_status = (0, 255, 0) # Verde para Liberado
                texto_status = "ACESSO LIBERADO"
                
                # Regista o log se for um novo utilizador ou se passou 10 segundos
                intervalo = (datetime.now() - tempo_ultimo_log).total_seconds()
                if id_usuario != ultimo_id_registrado or intervalo > 10:
                    if registrar_log(id_usuario, confianca):
                        ultimo_id_registrado = id_usuario
                        tempo_ultimo_log = datetime.now()
                        print(f"[ALERTA] Entrada autorizada: {nome_exibicao} (Conf: {round(confianca, 2)})")
            else:
                nome_exibicao = "DESCONHECIDO"
                cor_status = (0, 0, 255) # Vermelho para Negado
                texto_status = "ACESSO NEGADO"

            # Interface Visual Profissional
            cv2.rectangle(frame, (x, y), (x + l, y + a), cor_status, 2)
            cv2.rectangle(frame, (x, y-60), (x+l, y), cor_status, cv2.FILLED)
            cv2.putText(frame, nome_exibicao, (x + 5, y - 35), fonte, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Distancia: {round(confianca, 2)}", (x + 5, y - 10), fonte, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, texto_status, (x, y + a + 30), fonte, 0.8, cor_status, 2)

        # Exibição do Monitor
        cv2.imshow("Monitor de Segurança IFMA - 'Q' para Sair", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("\n[ENCERRANDO] Sistema finalizado. Verifique os logs em 'logs/historico_acessos.csv'.")
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    iniciar_reconhecimento()