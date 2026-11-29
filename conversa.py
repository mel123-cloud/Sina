"""Conversa do Sina: memória do diálogo, IA generativa (com plano B offline),
voz e uma página local com texto grande + avatar de Libras (VLibras).

Não depende de câmera nem de TensorFlow, então dá para testar sozinho.
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import PHRASES, PALAVRAS, RESPONSES

MODELO = "claude-sonnet-5-5"
MAX_TURNOS = 8          # quantas trocas a IA "lembra"

RECEITA_FRANGO_LARANJA = (
    "Receita simples: frango com laranja.\n"
    "1. Tempere o frango com sal e alho.\n"
    "2. Doure o frango na panela.\n"
    "3. Coloque suco de laranja e cozinhe até o frango ficar macio e sem parte rosa por dentro.\n"
    "4. Sirva com arroz.")


def prompt_sistema():
    falas = "; ".join(f'"{t}"' for t in PHRASES.values())
    palavras = ", ".join(PALAVRAS.values())
    return (
        "Você é o Sina, um assistente que conversa com uma pessoa que se comunica por Libras. "
        "Cada mensagem foi reconhecida pela câmera a partir de sinais e pode conter erros. "
        "A pessoa consegue dizer estas frases: " + falas + ". "
        "Ela também consegue fazer estes sinais isolados: " + palavras + ". "
        "Às vezes a mensagem chega como uma lista de sinais em ordem (por exemplo: RECEITA, FRANGO, LARANJA). "
        "Essa lista segue a gramática da Libras, e não a do português: interprete a INTENÇÃO "
        "(esse exemplo significa que a pessoa quer uma receita com frango e laranja). "
        "Se a intenção for ambígua, faça UMA pergunta que ela possa responder com sim ou não. "
        "Para conversar, use 1 ou 2 frases curtas. Para uma receita, dê no máximo 4 passos curtos, um por linha, "
        "e lembre de cozinhar bem as carnes. "
        "Use português simples, sem gírias e sem expressões figuradas, "
        "porque o português é segunda língua para muitos surdos. "
        "Seja acolhedor. Não finja ser humano. Você não é um serviço de emergência: "
        "se parecer urgente, diga para procurar uma pessoa por perto."
    )


class Conversa:
    def __init__(self, usar_llm=False, voz=True, voz_tipo="neural", voz_nome="pt-BR-FranciscaNeural",
                 voz_velocidade="+0%"):
        self.usar_llm = usar_llm
        self.voz = voz
        self.voz_tipo = voz_tipo            # "neural" (edge-tts, online) ou "windows" (offline)
        self.voz_nome = voz_nome
        self.voz_velocidade = voz_velocidade
        self._neural_falhou = False
        self._lock_voz = threading.Lock()
        self.historico = []      # o que a IA lembra (user/assistant)
        self.mensagens = []      # o que aparece na tela
        self.status = ""
        self.ocupado = False
        self.lock = threading.Lock()
        self._cliente = None
        self._contador = 0

    # ---------- estado para a tela ----------
    def _adicionar(self, quem, texto):
        self._contador += 1
        self.mensagens.append({"id": self._contador, "quem": quem, "texto": texto})

    def definir_status(self, texto):
        with self.lock:
            self.status = texto

    def estado(self):
        with self.lock:
            return {"mensagens": list(self.mensagens), "status": self.status, "ocupado": self.ocupado}

    def ultima(self, quem):
        with self.lock:
            for m in reversed(self.mensagens):
                if m["quem"] == quem:
                    return m["texto"]
        return ""

    # ---------- IA ----------
    def _pedir_llm(self, texto):
        try:
            if self._cliente is None:
                import anthropic
                self._cliente = anthropic.Anthropic()
            msgs = self.historico[-2 * MAX_TURNOS:] + [{"role": "user", "content": texto}]
            r = self._cliente.messages.create(model=MODELO, max_tokens=400,
                                              system=prompt_sistema(), messages=msgs)
            return r.content[0].text.strip()
        except Exception as e:
            print("[IA] Falha, usando resposta fixa:", e)
            return None

    def resposta_fixa(self, chave, palavras=None):
        """Plano B quando a IA não está disponível."""
        if palavras:
            if {"receita", "frango", "laranja"} <= set(palavras):
                return RECEITA_FRANGO_LARANJA
            return ("Entendi estes sinais: " + ", ".join(PALAVRAS[p] for p in palavras)
                    + ". Pode explicar com outros sinais?")
        return RESPONSES.get(chave, "Pode repetir, por favor?")

    def responder(self, chave, texto, exibir=None, palavras=None):
        """Registra a fala da pessoa, gera a resposta e devolve o texto.
        texto = o que vai para a IA; exibir = o que aparece na tela (opcional)."""
        with self.lock:
            self.ocupado = True
            self.status = "Pensando..."
            self._adicionar("voce", exibir or texto)
        resposta = self._pedir_llm(texto) if self.usar_llm else None
        if not resposta:
            resposta = self.resposta_fixa(chave, palavras)
        with self.lock:
            self.historico += [{"role": "user", "content": texto},
                               {"role": "assistant", "content": resposta}]
            self.historico = self.historico[-2 * MAX_TURNOS:]
            self._adicionar("sina", resposta)
            self.status = ""
            self.ocupado = False
        return resposta

    # ---------- voz ----------
    def falar(self, texto):
        """Voz neural (mais natural, precisa de internet); se falhar, usa a voz do sistema (offline)."""
        if not self.voz:
            return
        with self._lock_voz:
            if self.voz_tipo == "neural" and not self._neural_falhou:
                if self._falar_neural(texto):
                    return
            self._falar_sistema(texto)

    def _falar_neural(self, texto):
        try:
            import edge_tts
        except ImportError:
            print("[voz] edge-tts não instalado (python -m pip install edge-tts). Usando a voz do Windows.")
            self._neural_falhou = True
            return False
        caminho = None
        try:
            fd, caminho = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
            asyncio.run(edge_tts.Communicate(texto, self.voz_nome, rate=self.voz_velocidade).save(caminho))
            if os.path.getsize(caminho) == 0:
                raise RuntimeError("áudio vazio")
            self._tocar_mp3(caminho)
            return True
        except Exception as e:
            print(f"[voz] Voz neural indisponível ({e}). Usando a voz do Windows nesta sessão.")
            self._neural_falhou = True
            return False
        finally:
            if caminho and os.path.exists(caminho):
                try:
                    os.remove(caminho)
                except OSError:
                    pass

    @staticmethod
    def _tocar_mp3(caminho):
        if sys.platform == "win32":
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci(f'close sina_voz', None, 0, 0)
            if mci(f'open "{caminho}" type mpegvideo alias sina_voz', None, 0, 0) != 0:
                raise RuntimeError("o Windows não conseguiu abrir o áudio")
            try:
                mci('play sina_voz wait', None, 0, 0)
            finally:
                mci('close sina_voz', None, 0, 0)
        elif sys.platform == "darwin":
            subprocess.run(["afplay", caminho], check=True)
        else:
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", caminho], check=True)

    def _falar_sistema(self, texto):
        try:
            import pyttsx3
            motor = pyttsx3.init()
            for v in motor.getProperty("voices"):      # tenta achar voz em português
                if "pt" in (v.id + v.name).lower() or "portug" in v.name.lower():
                    motor.setProperty("voice", v.id)
                    break
            motor.say(texto)
            motor.runAndWait()
        except Exception as e:
            print("[voz] Erro:", e)


PAGINA = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sina</title>
<style>
  body{font-family:system-ui,sans-serif;margin:0;padding:16px 16px 140px;background:#f6f7f9;color:#1b1f24}
  h1{font-size:22px;margin:0 0 4px} p.sub{margin:0 0 16px;color:#5b6570}
  .msg{max-width:720px;margin:10px 0;padding:14px 18px;border-radius:14px;font-size:28px;line-height:1.35}
  .msg .texto{white-space:pre-wrap}
  .msg .quem{font-size:14px;color:#5b6570;margin-bottom:4px}
  .voce{background:#dbeafe;margin-left:auto} .sina{background:#fff;border:1px solid #d5dae0}
  button{margin-top:8px;font-size:16px;padding:8px 14px;border-radius:8px;border:1px solid #9aa4af;background:#fff;cursor:pointer}
  #status{position:fixed;left:0;right:0;bottom:0;padding:14px 18px;background:#1b1f24;color:#fff;font-size:24px;min-height:28px}
  #dica{display:none;background:#fff7e0;border:1px solid #f0d58a;padding:10px 14px;border-radius:10px;max-width:720px;margin:10px 0}
</style></head><body>
<h1>Sina</h1>
<p class="sub">Faça os sinais para a câmera. A resposta aparece aqui, em voz e (se ativado) no avatar de Libras.</p>
<div id="dica">Não consegui acionar o avatar automaticamente. Clique no ícone das mãos (VLibras) e depois no texto da resposta.</div>
<div id="chat"></div>
<div id="status">Aguardando sinal...</div>

<div vw class="enabled">
  <div vw-access-button class="active"></div>
  <div vw-plugin-wrapper><div class="vw-plugin-top-wrapper"></div></div>
</div>
<script src="https://vlibras.gov.br/app/vlibras-plugin.js"></script>
<script>try{ new window.VLibras.Widget('https://vlibras.gov.br/app'); }catch(e){ console.log('VLibras indisponivel', e); }</script>
<script>
const chat = document.getElementById('chat');
const statusEl = document.getElementById('status');
const dica = document.getElementById('dica');
let ultimoId = 0, ultimoTraduzido = 0, primeira = true;

function traduzir(texto){
  try{
    if (window.plugin && window.plugin.player && typeof window.plugin.player.translate === 'function'){
      window.plugin.player.translate(texto); return true;
    }
  }catch(e){ console.log(e); }
  dica.style.display = 'block'; return false;
}

function desenhar(msgs){
  chat.innerHTML = '';
  for (const m of msgs){
    const d = document.createElement('div'); d.className = 'msg ' + m.quem;
    const q = document.createElement('div'); q.className = 'quem';
    q.textContent = m.quem === 'voce' ? 'Você (sinais)' : 'Sina';
    const t = document.createElement('div'); t.className = 'texto'; t.textContent = m.texto;
    d.append(q, t);
    if (m.quem === 'sina'){
      const b = document.createElement('button'); b.textContent = 'Ver em Libras';
      b.onclick = () => traduzir(m.texto); d.append(b);
    }
    chat.append(d);
  }
  window.scrollTo(0, document.body.scrollHeight);
}

async function atualizar(){
  try{
    const e = await (await fetch('/estado', {cache:'no-store'})).json();
    statusEl.textContent = e.status || 'Aguardando sinal...';
    const ult = e.mensagens.length ? e.mensagens[e.mensagens.length - 1].id : 0;
    if (ult !== ultimoId){
      ultimoId = ult; desenhar(e.mensagens);
      const ms = e.mensagens[e.mensagens.length - 1];
      if (ms && ms.quem === 'sina' && ms.id !== ultimoTraduzido && !primeira){
        ultimoTraduzido = ms.id; traduzir(ms.texto);
      }
    }
    primeira = false;
  }catch(err){ statusEl.textContent = 'Sem conexão com o Sina...'; }
}
setInterval(atualizar, 500); atualizar();
</script></body></html>
"""


def iniciar_servidor(conversa, porta=8765):
    """Sobe a página local e devolve o endereço (ex.: http://127.0.0.1:8765)."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/estado"):
                corpo = json.dumps(conversa.estado(), ensure_ascii=False).encode("utf-8")
                tipo = "application/json; charset=utf-8"
            elif self.path in ("/", "/index.html"):
                corpo = PAGINA.encode("utf-8")
                tipo = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corpo)

        def log_message(self, *args):
            pass

    servidor = None
    for p in range(porta, porta + 10):
        try:
            servidor = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    if servidor is None:
        raise SystemExit("Não consegui abrir uma porta local para a página do Sina.")
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{servidor.server_address[1]}"
