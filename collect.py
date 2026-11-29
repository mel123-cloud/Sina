"""Grava o dataset. Uso:  python collect.py --person eu

Teclas:  0-9 = escolhe a frase | ESPAÇO = grava (contagem de 2 s) | Q = sair
Grave 30-50 amostras por frase, variando luz, fundo e distância.
"""
import argparse, os, time
import cv2
import numpy as np
from common import *

parser = argparse.ArgumentParser()
parser.add_argument("--person", required=True, help="nome/id de quem está gravando")
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()

os.makedirs("data", exist_ok=True)
for l in LABELS:
    os.makedirs(os.path.join("data", l), exist_ok=True)


def count(label):
    return len([f for f in os.listdir(os.path.join("data", label)) if f.endswith(".npy")])


cap = cv2.VideoCapture(args.camera)
current = 0
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)
        draw(frame, results)

        cv2.putText(frame, f"Frase [{current}]: {LABELS[current]}  ({count(LABELS[current])} amostras)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "ESPACO=gravar  0-9=trocar frase  Q=sair",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Coleta", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if ord("0") <= key <= ord("9") and key - ord("0") < len(LABELS):
            current = key - ord("0")
        if key == 32:  # ESPAÇO: contagem + gravação
            for i in (2, 1):
                ok, f = cap.read()
                f = cv2.flip(f, 1)
                cv2.putText(f, f"Prepare-se... {i}", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                cv2.imshow("Coleta", f)
                cv2.waitKey(1000)
            frames = []
            while len(frames) < RAW_FRAMES:
                ok, f = cap.read()
                if not ok:
                    break
                f = cv2.flip(f, 1)
                res = holistic.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                frames.append(extract_features(res))
                draw(f, res)
                cv2.putText(f, "GRAVANDO", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv2.imshow("Coleta", f)
                cv2.waitKey(1)
            if len(frames) == RAW_FRAMES:
                sample = np.array(frames[::STRIDE])  # (30, 201)
                name = f"{args.person}_{int(time.time() * 1000)}.npy"
                np.save(os.path.join("data", LABELS[current], name), sample)
cap.release()
cv2.destroyAllWindows()
