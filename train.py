"""Treina o modelo GRU.

  python train.py                       -> divisão aleatória estratificada
  python train.py --test-person maria   -> teste só com as gravações de 'maria'
                                           (avaliação por pessoa, a mais honesta)
"""
import argparse, os, glob
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from common import *

parser = argparse.ArgumentParser()
parser.add_argument("--test-person", default=None)
parser.add_argument("--epochs", type=int, default=150)
args = parser.parse_args()

X, y, persons = [], [], []
for idx, label in enumerate(LABELS):
    for path in glob.glob(os.path.join("data", label, "*.npy")):
        X.append(np.load(path))
        y.append(idx)
        persons.append(os.path.basename(path).split("_")[0])
if len(X) == 0:
    raise SystemExit(
        "\nNenhum exemplo encontrado na pasta 'data'.\n"
        "Rode primeiro:  python coleta.py --person SEUNOME  e grave os exemplos de cada frase.\n"
        "(Confira também se você está rodando este comando dentro da pasta do projeto.)")

X, y, persons = np.array(X), np.array(y, dtype=int), np.array(persons)

MIN_POR_CLASSE = 10
contagem = np.bincount(y, minlength=len(LABELS))
presentes = [i for i, c in enumerate(contagem) if c > 0]  # frases que já foram gravadas

if len(presentes) < 2:
    raise SystemExit("\nÉ preciso ter gravado pelo menos 2 classes (por exemplo 'nenhum' e uma frase) para treinar.")

faltam = [f"{LABELS[i]} ({contagem[i]} exemplos)" for i in presentes if contagem[i] < MIN_POR_CLASSE]
if faltam:
    raise SystemExit(f"\nPoucos exemplos (mínimo {MIN_POR_CLASSE} por frase). Faltam gravar: " + ", ".join(faltam))

ignoradas = [LABELS[i] for i in range(len(LABELS)) if i not in presentes]
if ignoradas:
    print("Frases ainda sem gravações (ignoradas por enquanto):", ", ".join(ignoradas))

print("Amostras:", X.shape, "| por classe:", np.bincount(y, minlength=len(LABELS)))

if args.test_person:
    test_mask = persons == args.test_person
    X_test, y_test = X[test_mask], y[test_mask]
    X_rest, y_rest = X[~test_mask], y[~test_mask]
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=42)
else:
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)


def augment(X, y, copies=4):
    """Ruído gaussiano + pequena variação de escala."""
    Xs, ys = [X], [y]
    for _ in range(copies):
        scale = np.random.uniform(0.9, 1.1, size=(len(X), 1, 1))
        Xs.append(X * scale + np.random.normal(0, 0.01, X.shape))
        ys.append(y)
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys)


X_train, y_train = augment(X_train, y_train)

model = models.Sequential([
    layers.Input(shape=(SEQ_LEN, FEATURES)),
    layers.GRU(64, return_sequences=True),
    layers.Dropout(0.3),
    layers.GRU(64),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(LABELS), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=32,
          callbacks=[callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

pred = model.predict(X_test).argmax(axis=1)
print("\nAcurácia no teste:", (pred == y_test).mean())
print(classification_report(y_test, pred, labels=presentes, target_names=[LABELS[i] for i in presentes], zero_division=0))
print("Ordem das classes:", [LABELS[i] for i in presentes])
print("Matriz de confusão:\n", confusion_matrix(y_test, pred, labels=presentes))
model.save("libras_model.keras")
print("Modelo salvo em libras_model.keras")
