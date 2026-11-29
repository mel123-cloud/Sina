# MVP Libras -> IA -> Voz

## Instalação (Python 3.9-3.12)
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    # Linux: sudo apt install espeak (necessário para pyttsx3)

## Passo a passo
1. Edite `LABELS`, `PHRASES` e `RESPONSES` em `common.py` com suas frases.
2. `python coleta.py --person eu`  -> grave 30-50 amostras por frase (inclusive "nenhum").
   Se possível, outras pessoas rodam com `--person nome`.
3. `python train.py`  (ou `--test-person nome` para avaliar por pessoa).
4. `python live.py`  (ou `--llm` com `export ANTHROPIC_API_KEY=...`).

## Usando vídeos gravados (celular, amigas, etc.)
1. Crie a pasta `videos/` com uma subpasta por frase (`videos/oi`, `videos/tudo_bem`...).
2. Nomeie cada vídeo começando pelo nome da pessoa: `mel_01.mp4`, `ana_01.mp4`.
3. Rode `python importar_videos.py` (converte para `data/`, o mesmo formato da coleta).
4. Rode `python train.py` normalmente.

## Sina v0.2: conversa com memória + avatar de Libras
    python sina.py --teclado --sem-voz    # testa a conversa e o avatar SEM câmera e SEM modelo
    python sina.py                        # câmera + modelo treinado (respostas fixas, offline)
    python sina.py --llm                  # IA generativa com memória (precisa de ANTHROPIC_API_KEY)
    python sina.py --confirmar            # confirma com o sinal SIM / NÃO antes de responder
A página abre no navegador: clique no ícone das mãos (VLibras) para ativar o avatar.

## Cenário da receita (várias palavras = uma mensagem)
    python sina.py --teclado --sem-voz
    > receita frango laranja        # simula 3 sinais seguidos
    > receita                       # ou palavra por palavra; fecha sozinho após 4 s de pausa
    > frango
    > enviar                        # (ou fecha a mensagem na hora)
Com `--llm` a IA interpreta a intenção dos sinais; sem `--llm` entra uma receita fixa (plano B).
Para usar com a câmera: grave as teclas 7 (receita), 8 (frango) e 9 (laranja) no coleta.py e rode o train.py de novo.

## Voz mais natural
    python -m pip install edge-tts                 # (ou: python -m pip install -r requirements.txt)
    python sina.py --teclado                       # voz neural (precisa de internet); se falhar, usa a voz do Windows
    python sina.py --voz windows                   # força a voz do Windows (offline)
    python sina.py --voz-nome pt-BR-AntonioNeural  # voz masculina
    python sina.py --voz-velocidade "-10%"         # um pouco mais devagar
    python -m edge_tts --list-voices               # lista as vozes disponíveis
