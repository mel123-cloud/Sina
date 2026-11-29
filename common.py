"""Configuração compartilhada: frases, respostas e extração de pontos (MediaPipe)."""
import numpy as np
import mediapipe as mp

SEQ_LEN = 30          # frames por amostra (depois da subamostragem)
STRIDE = 2            # pega 1 a cada 2 frames -> captura de 60 frames (~2 s)
RAW_FRAMES = SEQ_LEN * STRIDE

# A classe 0 deve ser sempre "nenhum" (pessoa parada / sem sinal).
# Edite esta lista com as frases do seu MVP.
LABELS = [
    "nenhum",
    "oi",
    "tudo_bem",
    "obrigado",
    "sim",
    "nao",
    "ajuda",
    # sinais isolados (palavras): várias palavras seguidas formam UMA mensagem
    "receita",
    "frango",
    "laranja",
]

# Texto exibido/falado para cada frase reconhecida
PHRASES = {
    "oi": "Oi!",
    "tudo_bem": "Tudo bem?",
    "obrigado": "Obrigado!",
    "sim": "Sim.",
    "nao": "Não.",
    "ajuda": "Eu preciso de ajuda.",
}

# Palavras (sinais isolados) e como aparecem na tela. Várias palavras em sequência
# viram uma mensagem, que a IA interpreta (ex.: RECEITA FRANGO LARANJA).
PALAVRAS = {
    "receita": "RECEITA",
    "frango": "FRANGO",
    "laranja": "LARANJA",
}

# Respostas fixas da IA (modo offline, mais seguro para a apresentação)
RESPONSES = {
    "oi": "Oi! Que bom te ver. Como posso ajudar?",
    "tudo_bem": "Estou bem, obrigada por perguntar! E você?",
    "obrigado": "De nada! Estou aqui para ajudar.",
    "sim": "Certo, entendi que sim.",
    "nao": "Certo, entendi que não.",
    "ajuda": "Claro, já estou aqui. Me diga o que você precisa.",
}


def sem_acento(texto):
    """O OpenCV não desenha acentos na tela; esta função os remove só para exibição."""
    import unicodedata
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

N_POSE = 25  # só o corpo da cintura para cima (landmarks 0-24: inclui nariz, olhos e orelhas)

# 15 pontos-chave do rosto (da malha de 468 pontos do MediaPipe):
# sobrancelhas (6), pálpebras (4), boca (4) e queixo (1)
FACE_IDX = [70, 105, 107, 300, 334, 336,   # sobrancelhas
            159, 145, 386, 374,            # pálpebras (olho aberto/fechado)
            61, 291, 13, 14,               # cantos e centro da boca
            152]                           # queixo
NOSE_TIP, CHEEK_L, CHEEK_R = 1, 234, 454   # referências para normalizar o rosto

FEATURES = N_POSE * 3 + 21 * 3 * 2 + len(FACE_IDX) * 3  # 75 + 126 + 45 = 246


def _to_array(landmarks, n=None):
    pts = np.array([[l.x, l.y, l.z] for l in landmarks.landmark], dtype=np.float32)
    return pts[:n] if n else pts


def extract_features(results):
    """Converte o resultado do MediaPipe Holistic em um vetor de 246 números,
    normalizado pela posição/tamanho dos ombros (invariante a distância e posição)."""
    if results.pose_landmarks:
        pose = _to_array(results.pose_landmarks, N_POSE)
        ref = (pose[11] + pose[12]) / 2
        scale = np.linalg.norm(pose[11][:2] - pose[12][:2]) + 1e-6
        pose_n = ((pose - ref) / scale).flatten()
    else:
        ref, scale = np.zeros(3, dtype=np.float32), 1.0
        pose_n = np.zeros(N_POSE * 3, dtype=np.float32)

    def hand(h):
        if h is None:
            return np.zeros(63, dtype=np.float32)
        return ((_to_array(h) - ref) / scale).flatten()

    # Rosto: normalizado pelo próprio rosto (nariz como origem, largura da face como escala),
    # para que pequenos movimentos de sobrancelha/boca fiquem visíveis.
    if results.face_landmarks:
        face = _to_array(results.face_landmarks)
        largura = np.linalg.norm(face[CHEEK_L][:2] - face[CHEEK_R][:2]) + 1e-6
        face_n = ((face[FACE_IDX] - face[NOSE_TIP]) / largura).flatten()
    else:
        face_n = np.zeros(len(FACE_IDX) * 3, dtype=np.float32)

    return np.concatenate([pose_n, hand(results.left_hand_landmarks),
                           hand(results.right_hand_landmarks), face_n]).astype(np.float32)


def hands_visible(results):
    return results.left_hand_landmarks is not None or results.right_hand_landmarks is not None


def draw(frame, results):
    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
