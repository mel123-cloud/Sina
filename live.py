"""Demo ao vivo: câmera -> reconhecimento -> texto + voz (+ resposta da IA).

  python live.py            -> respostas fixas (offline, ideal para apresentar)
  python live.py --llm      -> usa a API do Claude (precisa de ANTHROPIC_API_KEY)
"""
import argparse, threading, time
from collections import deque
import cv2
import numpy as np
import tensorflow as tf
from common import *

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--llm", action="store_true")
parser.add_argument("--threshold", type=float, default=0.85)
args = parser.parse_args()

model = tf.keras.models.load_model("libras_model.keras")


def speak(text):
    def _run():
        try:
            import pyttsx3
            engine = pyttsx3.init()
            for v in engine.getProperty("voices"):  # tenta achar voz em português
                if "pt" in (v.id + v.name).lower() or "portug" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("Erro de voz:", e)
    threading.Thread(target=_run, daemon=True).start()


def ai_reply(phrase):
    if not args.llm:
        return RESPONSES[phrase]
    try:
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=150,
            system="Você é um assistente acessível que conversa com uma pessoa surda que se comunica em Libras. "
                   "Responda em português, de forma curta (1-2 frases), simples e acolhedora.",
            messages=[{"role": "user", "content": PHRASES[phrase]}])
        return msg.content[0].text
    except Exception as e:
        print("Erro no LLM, usando resposta fixa:", e)
        return RESPONSES[phrase]


buffer = deque(maxlen=RAW_FRAMES)
recent = deque(maxlen=5)           # votação para estabilizar a previsão
last_trigger = 0
COOLDOWN = 4.0
status_text, reply_text, reply_shown, conf = "Aguardando sinal...", "", "", 0.0
frame_count = 0

cap = cv2.VideoCapture(args.camera)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw(frame, results)
        buffer.append(extract_features(results))
        frame_count += 1

        # prevê a cada 5 frames, quando o buffer estiver cheio e houver mão visível
        if len(buffer) == RAW_FRAMES and frame_count % 5 == 0 and hands_visible(results):
            seq = np.array(list(buffer)[::STRIDE])[None, ...]
            probs = model.predict(seq, verbose=0)[0]
            idx = int(probs.argmax())
            conf = float(probs[idx])
            recent.append(idx if conf >= args.threshold else 0)

            if (len(recent) == recent.maxlen and len(set(recent)) == 1 and recent[0] != 0
                    and time.time() - last_trigger > COOLDOWN):
                phrase = LABELS[recent[0]]
                last_trigger = time.time()
                status_text = sem_acento(f"Voce disse: {PHRASES[phrase]}")
                reply_text = ai_reply(phrase)
                reply_shown = sem_acento(reply_text)
                print(status_text, "|", reply_text)
                speak(reply_text)
                recent.clear()
                buffer.clear()

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"IA: {reply_shown}"[:70], (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"conf: {conf:.2f}", (frame.shape[1] - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Libras IA", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()
