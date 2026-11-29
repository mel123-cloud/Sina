"""Sina v0.2: conversa por sinais.
câmera -> reconhecimento -> IA com memória -> texto grande + voz + avatar de Libras (página local)

  python sina.py                 respostas fixas (funciona sem internet)
  python sina.py --llm           IA generativa (precisa da variável ANTHROPIC_API_KEY)
  python sina.py --confirmar     pede confirmação com o sinal SIM / NÃO antes de enviar
  python sina.py --teclado       simula o reconhecimento digitando (testa a conversa e o avatar
                                 sem câmera e sem modelo treinado)
  Opções úteis: --sem-voz  --voz windows  --voz-nome pt-BR-AntonioNeural  --sem-navegador  --camera 1
"""
import argparse
import os
import threading
import time
import webbrowser
from collections import deque

from common import *            # LABELS, PHRASES, RAW_FRAMES, STRIDE, extract_features, ...
from conversa import Conversa, iniciar_servidor

COOLDOWN = 2.5                  # segundos entre dois reconhecimentos
PRAZO_CONFIRMACAO = 10.0        # segundos para responder SIM / NÃO
PAUSA_MENSAGEM = 4.0            # segundos sem novo sinal para fechar uma mensagem de várias palavras


class Controle:
    """Decide o que fazer quando algo é reconhecido:
    - frase pronta (oi, ajuda...): envia (ou pede confirmação);
    - palavra (receita, frango...): junta com as próximas até uma pausa e envia como UMA mensagem."""

    def __init__(self, conversa, confirmar):
        self.conversa = conversa
        self.confirmar = confirmar
        self.palavras = []
        self.prazo_msg = None
        self.pendente = None        # (tipo, valor, prazo)
        self.lock = threading.RLock()
        threading.Thread(target=self._relogio, daemon=True).start()

    def _relogio(self):
        while True:
            time.sleep(0.2)
            self.checar_prazo()

    def tratar(self, item):
        with self.lock:
            if self.conversa.estado()["ocupado"]:
                return
            if self.pendente and item in ("sim", "nao"):
                tipo, valor, _ = self.pendente
                self.pendente = None
                if item == "sim":
                    self.conversa.definir_status("")
                    self._disparar(tipo, valor)
                else:
                    self.conversa.definir_status("Cancelado. Sinalize de novo.")
                return
            if item in PALAVRAS:
                self.palavras.append(item)
                self.prazo_msg = time.time() + PAUSA_MENSAGEM
                self.conversa.definir_status("Sinais: " + " ".join(PALAVRAS[p] for p in self.palavras))
                return
            self._pedir("frase", item)

    def enviar_mensagem(self):
        """Fecha a mensagem de palavras acumuladas e envia."""
        with self.lock:
            if not self.palavras:
                return
            msg, self.palavras, self.prazo_msg = list(self.palavras), [], None
            self._pedir("msg", msg)

    def checar_prazo(self):
        with self.lock:
            agora = time.time()
            if self.palavras and self.prazo_msg and agora > self.prazo_msg:
                self.enviar_mensagem()
            if self.pendente and agora > self.pendente[2]:
                self.pendente = None
                self.conversa.definir_status("")

    def _pedir(self, tipo, valor):
        if not self.confirmar:
            self._disparar(tipo, valor)
            return
        if tipo == "frase":
            pergunta = f"Você quis dizer: {PHRASES[valor]}"
        else:
            pergunta = "Você sinalizou: " + " ".join(PALAVRAS[p] for p in valor)
        self.pendente = (tipo, valor, time.time() + PRAZO_CONFIRMACAO)
        self.conversa.definir_status(pergunta + "  -> sinalize SIM ou NÃO")

    def _disparar(self, tipo, valor):
        def tarefa():
            if tipo == "frase":
                resposta = self.conversa.responder(valor, PHRASES[valor])
                mostrado = PHRASES[valor]
            else:
                glosas = ", ".join(PALAVRAS[p] for p in valor)
                resposta = self.conversa.responder(
                    "msg", f"Sinais reconhecidos, em ordem: {glosas}.",
                    exibir=" · ".join(PALAVRAS[p] for p in valor), palavras=valor)
                mostrado = glosas
            print(f"Voce: {mostrado}  |  Sina: {resposta}")
            self.conversa.falar(resposta)
        threading.Thread(target=tarefa, daemon=True).start()


def modo_teclado(ctrl):
    print("\nModo teclado. Digite o número ou o nome de uma frase ou palavra.")
    print("Várias palavras na mesma linha formam uma mensagem (ex.: receita frango laranja).")
    print("'enviar' fecha a mensagem agora (senão fecha sozinho após uma pausa) | 'q' sai.")
    for i, nome in enumerate(LABELS):
        if nome != "nenhum":
            print(f"  {i} = {nome}" + ("   (palavra)" if nome in PALAVRAS else ""))
    while True:
        try:
            linha = input("> ").strip().lower()
        except EOFError:
            break
        if linha in ("q", "sair"):
            break
        if linha == "enviar":
            ctrl.enviar_mensagem()
        else:
            itens = [LABELS[int(t)] if t.isdigit() and 0 < int(t) < len(LABELS) else t
                     for t in linha.split()]
            validos = [t for t in itens if t in PHRASES or t in PALAVRAS]
            if not validos or len(validos) != len(itens):
                print("Não conheço alguma dessas frases/palavras.")
                continue
            for t in validos:
                ctrl.tratar(t)
            if len(validos) > 1 and all(t in PALAVRAS for t in validos):
                ctrl.enviar_mensagem()
        time.sleep(0.3)
        while ctrl.conversa.estado()["ocupado"]:
            time.sleep(0.1)
    time.sleep(0.5)


def modo_camera(ctrl, args):
    if not os.path.exists("libras_model.keras"):
        raise SystemExit("Não achei 'libras_model.keras'. Rode antes:  python train.py "
                         "(ou use  python sina.py --teclado  para testar sem modelo).")
    import cv2
    import numpy as np
    import tensorflow as tf

    model = tf.keras.models.load_model("libras_model.keras")

    buffer = deque(maxlen=RAW_FRAMES)
    recentes = deque(maxlen=5)          # votação para estabilizar a previsão
    ultimo = 0.0
    conf = 0.0
    n = 0

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Não consegui abrir a câmera. Tente --camera 1")
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw(frame, res)
            buffer.append(extract_features(res))
            n += 1

            if len(buffer) == RAW_FRAMES and n % 5 == 0 and hands_visible(res):
                seq = np.array(list(buffer)[::STRIDE])[None, ...]
                probs = model.predict(seq, verbose=0)[0]
                idx = int(probs.argmax())
                conf = float(probs[idx])
                recentes.append(idx if conf >= args.threshold else 0)
                if (len(recentes) == recentes.maxlen and len(set(recentes)) == 1 and recentes[0] != 0
                        and time.time() - ultimo > COOLDOWN):
                    ultimo = time.time()
                    ctrl.tratar(LABELS[recentes[0]])
                    recentes.clear()
                    buffer.clear()

            st = ctrl.conversa.estado()
            linha1 = st["status"] or ("Voce: " + ctrl.conversa.ultima("voce"))
            linha2 = "Sina: " + ctrl.conversa.ultima("sina")
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
            cv2.putText(frame, sem_acento(linha1)[:60], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, sem_acento(linha2)[:70], (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"conf: {conf:.2f}", (frame.shape[1] - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Sina", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--llm", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--teclado", action="store_true")
    p.add_argument("--sem-voz", action="store_true")
    p.add_argument("--voz", choices=["neural", "windows"], default="neural",
                   help="neural = mais natural (internet); windows = robótica, funciona offline")
    p.add_argument("--voz-nome", default="pt-BR-FranciscaNeural",
                   help="outra opção: pt-BR-AntonioNeural (veja a lista com: python -m edge_tts --list-voices)")
    p.add_argument("--voz-velocidade", default="+0%", help='ex.: "-10%%" mais devagar, "+10%%" mais rápido')
    p.add_argument("--sem-navegador", action="store_true")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--porta", type=int, default=8765)
    args = p.parse_args()

    if args.llm and not os.environ.get("ANTHROPIC_API_KEY"):
        print("AVISO: ANTHROPIC_API_KEY não está definida; vou usar as respostas fixas.")

    conversa = Conversa(usar_llm=args.llm, voz=not args.sem_voz, voz_tipo=args.voz,
                        voz_nome=args.voz_nome, voz_velocidade=args.voz_velocidade)
    url = iniciar_servidor(conversa, args.porta)
    print(f"Página do Sina: {url}   (clique no ícone das mãos para ativar o avatar de Libras)")
    if not args.sem_navegador:
        webbrowser.open(url)

    ctrl = Controle(conversa, args.confirmar)
    if args.teclado:
        modo_teclado(ctrl)
    else:
        modo_camera(ctrl, args)


if __name__ == "__main__":
    main()
