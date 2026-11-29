"""
Importar vídeos para o treino (Projeto Sina)
----------------------------------------------
Converte vídeos curtos de sinais (gravados no celular, na webcam, enviados por
uma amiga etc.) para o MESMO formato da coleta (.npy), para o train.py usar.

ORGANIZAÇÃO DAS PASTAS
  videos/                    <- você cria esta pasta (ao lado do coleta.py)
    oi/                      <- o NOME DA PASTA é a frase (igual ao LABELS)
      mel_01.mp4             <- o começo do nome do arquivo, antes do primeiro
      mel_02.mp4                '_', é a PESSOA (usado no teste por pessoa)
      ana_01.mp4
    tudo_bem/
      mel_01.mp4
      ...
    nenhum/
      ...

COMO USAR
  python importar_videos.py
  python importar_videos.py --sem-espelhar     (se o vídeo já estiver espelhado)

REGRAS PARA OS VÍDEOS
  - Um sinal por vídeo, com cerca de 1,5 a 3 segundos.
  - Comece com as mãos paradas e termine com as mãos paradas.
  - Rosto, ombros e as duas mãos sempre visíveis.
"""

import argparse
import os

import cv2
import numpy as np

from common import *  # LABELS, SEQ_LEN, extract_features, hands_visible, mp_holistic

EXTENSOES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp")
MIN_FRAMES_COM_MAO = 0.3   # descarta o vídeo se a mão aparecer em menos de 30% dos frames
LADO_MAX = 960             # reduz vídeos muito grandes (fica mais rápido)


def processar_video(caminho, espelhar):
    """Lê o vídeo inteiro e devolve (sequência (30, 246), fração de frames com mão).
    O vídeo todo é "esticado/encolhido" para 30 passos de tempo."""
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        return None, 0.0

    caracteristicas, com_mao = [], 0
    # um Holistic novo por vídeo: o rastreamento começa do zero em cada sinal
    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if espelhar:
                frame = cv2.flip(frame, 1)  # igual ao coleta.py e ao live.py
            h, w = frame.shape[:2]
            if max(h, w) > LADO_MAX:
                s = LADO_MAX / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            caracteristicas.append(extract_features(res))
            com_mao += hands_visible(res)
    cap.release()

    if len(caracteristicas) < SEQ_LEN:
        return None, 0.0

    idx = np.linspace(0, len(caracteristicas) - 1, SEQ_LEN).round().astype(int)
    seq = np.array(caracteristicas, dtype=np.float32)[idx]
    return seq, com_mao / len(caracteristicas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pasta", default="videos", help="pasta com os vídeos (uma subpasta por frase)")
    parser.add_argument("--saida", default="data", help="pasta de saída (a mesma que o train.py lê)")
    parser.add_argument("--sem-espelhar", action="store_true",
                        help="não espelhar os vídeos (use se eles já vierem espelhados)")
    args = parser.parse_args()

    if not os.path.isdir(args.pasta):
        raise SystemExit(f"Pasta '{args.pasta}' não encontrada. Crie-a ao lado do importar_videos.py, "
                         f"com uma subpasta por frase (ex.: {args.pasta}/oi/mel_01.mp4).")

    # avisa sobre subpastas com nome que não existe em LABELS (erro de digitação)
    for nome in sorted(os.listdir(args.pasta)):
        if os.path.isdir(os.path.join(args.pasta, nome)) and nome not in LABELS:
            print(f"AVISO: a pasta '{nome}' não corresponde a nenhuma frase de LABELS e será ignorada.")

    total_ok, total_descartados = 0, 0
    for frase in LABELS:
        pasta_frase = os.path.join(args.pasta, frase)
        if not os.path.isdir(pasta_frase):
            continue
        os.makedirs(os.path.join(args.saida, frase), exist_ok=True)

        arquivos = sorted(f for f in os.listdir(pasta_frase) if f.lower().endswith(EXTENSOES))
        ok_frase = 0
        for arq in arquivos:
            caminho = os.path.join(pasta_frase, arq)
            stem = os.path.splitext(arq)[0]
            pessoa = stem.split("_")[0].lower() if "_" in stem else "video"

            seq, frac_mao = processar_video(caminho, espelhar=not args.sem_espelhar)
            if seq is None:
                print(f"  [descartado] {frase}/{arq}: não foi possível ler (ou é curto demais).")
                total_descartados += 1
                continue
            if frase != "nenhum" and frac_mao < MIN_FRAMES_COM_MAO:
                print(f"  [descartado] {frase}/{arq}: mão detectada em só {frac_mao:.0%} dos frames.")
                total_descartados += 1
                continue

            # nome fixo: rodar de novo sobrescreve em vez de duplicar
            np.save(os.path.join(args.saida, frase, f"{pessoa}_v_{stem}.npy"), seq)
            ok_frase += 1

        print(f"{frase}: {ok_frase} de {len(arquivos)} vídeos importados")
        total_ok += ok_frase

    print(f"\nPronto: {total_ok} importados, {total_descartados} descartados.")
    print("Próximo passo:  python train.py")


if __name__ == "__main__":
    main()
