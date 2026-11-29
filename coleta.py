"""
Coleta de Dados - Reconhecimento de Libras (Projeto Sina)
-----------------------------------------------------------
Versão adaptada do script original. Liga a webcam, detecta MÃOS e CORPO
usando o MediaPipe Holistic e grava exemplos de cada frase.

Como usar:
1. Rode:  python coleta.py --person eu
2. Aperte um número (0 a 6) para escolher a frase que vai gravar.
3. Aperte 'g': uma contagem de 3 segundos começa, depois a gravação
   acontece sozinha por 2 segundos. Faça o gesto durante a gravação.
4. Repita o passo 3 várias vezes (30 a 50 exemplos por frase).
5. Aperte 'u' para desfazer (apagar) o último exemplo gravado.
6. Aperte 'q' para sair.

Dica: grave também a classe "nenhum" (tecla 0): fique parada ou mexa as
mãos SEM fazer sinal. Isso ensina o sistema a ficar quieto.
"""

import argparse
import os
import time

import cv2
import numpy as np

from common import *  # LABELS, SEQ_LEN, STRIDE, RAW_FRAMES, extract_features, ...


# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_DADOS = "data"        # o train.py lê desta pasta
CONTAGEM_REGRESSIVA = 3     # segundos antes de gravar
MIN_FRAMES_COM_MAO = 0.3    # exemplo é descartado se a mão aparecer em menos de 30% dos frames


# ============================================================
# FUNÇÕES
# ============================================================

def contar_amostras(frase):
    """Quantos exemplos já existem para essa frase."""
    pasta = os.path.join(PASTA_DADOS, frase)
    return len([f for f in os.listdir(pasta) if f.endswith(".npy")])


def salvar_exemplo(sequencia, frase, pessoa):
    """Salva o exemplo como arquivo .npy (formato que o train.py lê)."""
    nome = f"{pessoa}_{int(time.time() * 1000)}.npy"
    caminho = os.path.join(PASTA_DADOS, frase, nome)
    np.save(caminho, sequencia)
    return caminho


def mostrar(frame, resultados, linhas):
    """Desenha os pontos e os textos na tela (sem acentos: o OpenCV não suporta)."""
    draw(frame, resultados)
    for i, (texto, cor) in enumerate(linhas):
        cv2.putText(frame, texto, (10, 30 + 30 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)
    cv2.imshow("Coleta de dados - Libras (Sina)", frame)


def ler_frame(cap, holistic):
    ok, frame = cap.read()
    if not ok:
        return None, None
    frame = cv2.flip(frame, 1)  # espelha a imagem, fica mais natural
    resultados = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frame, resultados


def gravar_exemplo(cap, holistic, frase):
    """Faz a contagem regressiva e grava RAW_FRAMES frames (2 s).
    Retorna a sequência (30, 246) ou None se a gravação falhar."""
    # contagem regressiva
    inicio = time.time()
    while time.time() - inicio < CONTAGEM_REGRESSIVA:
        frame, res = ler_frame(cap, holistic)
        if frame is None:
            return None
        restante = CONTAGEM_REGRESSIVA - int(time.time() - inicio)
        mostrar(frame, res, [(f"Prepare-se... {restante}", (0, 255, 255)),
                             (f"Frase: {frase}", (255, 255, 255))])
        cv2.waitKey(1)

    # gravação
    sequencia, com_mao = [], 0
    while len(sequencia) < RAW_FRAMES:
        frame, res = ler_frame(cap, holistic)
        if frame is None:
            return None
        sequencia.append(extract_features(res))  # frame sem mão vira zeros (mantém o ritmo)
        com_mao += hands_visible(res)
        mostrar(frame, res, [(f"GRAVANDO... {len(sequencia)}/{RAW_FRAMES}", (0, 0, 255)),
                             (f"Frase: {frase}", (255, 255, 255))])
        cv2.waitKey(1)

    # controle de qualidade (não vale para "nenhum", que pode ficar sem mãos)
    if frase != "nenhum" and com_mao / RAW_FRAMES < MIN_FRAMES_COM_MAO:
        print("Exemplo descartado: a mão quase não foi detectada. Tente de novo.")
        return None

    return np.array(sequencia[::STRIDE], dtype=np.float32)  # 60 frames -> 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="eu", help="quem está gravando (use só letras, sem '_')")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    for frase in LABELS:
        os.makedirs(os.path.join(PASTA_DADOS, frase), exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Erro: não foi possível acessar a webcam. Tente --camera 1")
        return

    atual = 0          # índice da frase escolhida
    ultimo = None      # caminho do último exemplo salvo (para desfazer)

    print("Frases:", {i: f for i, f in enumerate(LABELS)})
    print("Controles: 0-9 troca a frase | g grava | u desfaz o último | q sai\n")

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            frame, res = ler_frame(cap, holistic)
            if frame is None:
                print("Erro ao ler frame da webcam.")
                break

            frase = LABELS[atual]
            mostrar(frame, res, [
                (f"Frase [{atual}]: {frase}", (0, 255, 0)),
                (f"Exemplos: {contar_amostras(frase)}", (255, 255, 0)),
                ("g=gravar  u=desfazer  q=sair", (255, 255, 255)),
            ])

            tecla = cv2.waitKey(1) & 0xFF

            if ord("0") <= tecla <= ord("9") and tecla - ord("0") < len(LABELS):
                atual = tecla - ord("0")
            elif tecla == ord("g"):
                seq = gravar_exemplo(cap, holistic, frase)
                if seq is not None:
                    ultimo = salvar_exemplo(seq, frase, args.person)
                    print(f"Exemplo salvo: {ultimo}")
            elif tecla == ord("u") and ultimo and os.path.exists(ultimo):
                os.remove(ultimo)
                print(f"Apagado: {ultimo}")
                ultimo = None
            elif tecla == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
