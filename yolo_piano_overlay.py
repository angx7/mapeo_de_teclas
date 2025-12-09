import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
import time
import pyaudio
import threading

# =========================
# Configuración General
# =========================
MODEL_PATH = "runs/detect/train/weights/best.pt"  
CONF_TH = 0.5
IMG_SIZE = 640
BLACK_H_RATIO = 0.60
MERGE_ALL_BOXES = True

# Configuración de Audio
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
CHUNK = 1024
NOTE_THRESHOLD = 500000 # Ajustar según sensibilidad del micro (empezar alto si hay ruido)

# --- Constantes Musicales (RANGO C2 - B6) ---
WHITE_NOTES_ORDER = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
BLACK_AFTER = {'C': 'C#', 'D': 'D#', 'F': 'F#', 'G': 'G#', 'A': 'A#'}
MIDI_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Rango MIDI: C2 (36) hasta B6 (95)
START_MIDI_NUM = 36 
END_MIDI_NUM = 96   
A4_FREQ = 440.0
A4_MIDI_NUM = 69

# --- Variables Globales ---
PLAYED_NOTES_AUDIO = set()
AUDIO_LOCK = threading.Lock()
NOTE_TO_FREQUENCY = {}

# Configuración Visual
STATIC_ROI_RATIO = 0.8
DB_THRESHOLD_SEC = 0.3 # Aumentado ligeramente para evitar rebotes
TIP_LANDMARKS = [4, 8, 12, 16, 20]
HIGHLIGHT_COLOR = (0, 0, 255)       # Rojo: Solo visual
AUDIO_HIGHLIGHT_COLOR = (0, 255, 0) # Verde: Solo Audio
MATCH_COLOR = (0, 165, 255)         # Naranja: Confirmado (Audio + Visual)

# Variables de Registro
LAST_PRESS_TIME = {}
SEQUENCE_OF_NOTES = []

# Configuración MediaPipe
mp_hands = mp.solutions.hands
HANDS = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# =========================
# 1. Generación de Datos (Frecuencias y Etiquetas)
# =========================

def generate_key_data_c2_b6():
    """Genera la lista de (etiqueta, frecuencia) para el rango C2-B6."""
    global NOTE_TO_FREQUENCY
    notes_list = []
    
    k0 = A4_MIDI_NUM
    f0 = A4_FREQ
    
    for k in range(START_MIDI_NUM, END_MIDI_NUM):
        # Fórmula de Frecuencia
        frequency = f0 * (2**((k - k0) / 12.0))
        
        # Etiqueta
        octave = (k // 12) - 1
        note_name = MIDI_NOTES[k % 12]
        note_label = f"{note_name}{octave}"
        
        NOTE_TO_FREQUENCY[note_label] = frequency
        notes_list.append((note_label, frequency))
        
    return notes_list

# Generamos la lista maestra globalmente
NOTES_FREQUENCIES_LIST = generate_key_data_c2_b6()

# =========================
# 2. Procesamiento de Audio
# =========================

def audio_processor():
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    print("--- Audio Processor Iniciado (Rango C2-B6) ---")

    # Crear rangos de frecuencia para búsqueda rápida
    # Cada nota detectará frecuencias desde "mitad de camino a la anterior" hasta "mitad de camino a la siguiente"
    NOTE_RANGES = {}
    for i, (note, freq) in enumerate(NOTES_FREQUENCIES_LIST):
        
        if i == 0:
            low = freq * (2**(-0.5/12))
        else:
            low = (freq + NOTES_FREQUENCIES_LIST[i-1][1]) / 2

        if i == len(NOTES_FREQUENCIES_LIST) - 1:
            high = freq * (2**(0.5/12))
        else:
            high = (freq + NOTES_FREQUENCIES_LIST[i+1][1]) / 2
            
        NOTE_RANGES[note] = (low, high)

    while True:
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.int16)

            # FFT
            fft_data = np.fft.fft(audio_data)
            fft_magnitude = np.abs(fft_data)[:CHUNK // 2]
            freq_bins = np.fft.fftfreq(CHUNK, 1.0/RATE)[:CHUNK // 2]

            # Umbral dinámico simple (opcional: usar np.max(fft_magnitude) * factor)
            current_max = np.max(fft_magnitude)
            threshold = max(NOTE_THRESHOLD, current_max * 0.4) 

            # Encontrar picos
            peak_indices = np.where(fft_magnitude > threshold)[0]
            
            current_played = set()

            # Analizar los picos encontrados
            for idx in peak_indices:
                freq_val = freq_bins[idx]
                
                # Ignoramos frecuencias muy bajas o muy altas fuera del rango útil
                if freq_val < 60 or freq_val > 2100: continue 

                # Buscar a qué nota corresponde esta frecuencia
                for note_label, (low, high) in NOTE_RANGES.items():
                    if low <= freq_val <= high:
                        current_played.add(note_label)
                        break
            
            with AUDIO_LOCK:
                global PLAYED_NOTES_AUDIO
                PLAYED_NOTES_AUDIO = current_played

        except Exception as e:
            print(f"Error Audio: {e}")
            break

# =========================
# 3. Generación de Layout Visual (C2-B6)
# =========================

def generate_labels_c2_b6():
    """Genera las etiquetas visuales correspondientes solo a C2-B6."""
    white_labels = []
    black_specs = []
    
    # Octavas completas incluidas: 2, 3, 4, 5, 6
    for o in range(2, 7):
        for n in WHITE_NOTES_ORDER:
            # Nota Blanca
            label = f"{n}{o}"
            white_labels.append(label)
            
            # Nota Negra asociada (si existe)
            if n in BLACK_AFTER:
                black_label = f"{BLACK_AFTER[n]}{o}"
                # La negra va después de la blanca actual (índice actual)
                idx_white = len(white_labels) - 1
                black_specs.append((idx_white, black_label))
                
    return white_labels, black_specs

def generate_keyboard_layout(x, y, total_w, total_h, black_h_ratio=0.60):
    whites_labels, blacks_spec = generate_labels_c2_b6()
    whites, blacks = [], []
    
    nW = len(whites_labels)
    if nW == 0: return [], []
    
    ww = total_w / float(nW)

    # Generar Blancas
    for i, lab in enumerate(whites_labels):
        kx = int(round(x + i * ww))
        whites.append({'rect': (kx, y, int(round(ww)), total_h), 'label': lab})

    # Generar Negras
    bw = int(round(ww * 0.6))
    bh = int(round(total_h * black_h_ratio))
    
    for i_left, blabel in blacks_spec:
        if i_left + 1 >= len(whites): continue
        L = whites[i_left]['rect']
        R = whites[i_left + 1]['rect']
        
        # Centro entre las dos blancas
        left_edge = L[0] + L[2]
        right_edge = R[0]
        cx = int((left_edge + right_edge) / 2)
        kx = int(cx - bw // 2)
        
        blacks.append({'rect': (kx, y, bw, bh), 'label': blabel})
        
    return whites, blacks

# =========================
# 4. Utilidades de Dibujo y Lógica
# =========================

def draw_filled_rect_alpha(frame, x, y, w, h, color_bgr, alpha):
    ov = frame.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), color_bgr, -1)
    cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0, frame)

def get_key_base_color(key_label):
    if '#' in key_label: return (25, 25, 25), 0.95
    return (245, 245, 245), 0.85

def check_key_press(finger_x, finger_y, whites, blacks):
    # 1. Checar Negras (prioridad visual por estar encima)
    for k in blacks:
        kx, ky, kw, kh = k['rect']
        if kx <= finger_x <= kx + kw and ky <= finger_y <= ky + kh:
            return k['label']
    # 2. Checar Blancas
    for k in whites:
        kx, ky, kw, kh = k['rect']
        # Recortamos un poco el área de detección superior para no solapar con negras falsamente
        if kx <= finger_x <= kx + kw and ky <= finger_y <= ky + kh:
            return k['label']
    return None

def draw_keyboard(frame, x, y, w, h, black_h_ratio=0.60, highlighted_visual=[], highlighted_audio=[]):
    whites, blacks = generate_keyboard_layout(x, y, w, h, black_h_ratio)
    
    # Función interna para dibujar
    def draw_keys(keys_list):
        for k in keys_list:
            kx, ky, kw, kh = k['rect']
            color, alpha = get_key_base_color(k['label'])
            
            in_visual = k['label'] in highlighted_visual
            in_audio = k['label'] in highlighted_audio
            
            if in_visual and in_audio:
                color = MATCH_COLOR
                alpha = 1.0
            elif in_visual:
                color = HIGHLIGHT_COLOR
                alpha = 0.9
            elif in_audio:
                color = AUDIO_HIGHLIGHT_COLOR
                alpha = 0.8
                
            draw_filled_rect_alpha(frame, kx, ky, kw, kh, color, alpha)
            cv2.rectangle(frame, (kx, ky), (kx + kw, ky + kh), (30, 30, 30), 1)
            
            # Texto
            font_s = 0.4 if '#' in k['label'] else 0.5
            y_pos = int(ky + kh * 0.85)
            cx = kx + kw // 2
            cv2.putText(frame, k['label'], (cx - 10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_s, (50, 50, 50), 1, cv2.LINE_AA)

    # Dibujamos blancas primero, luego negras encima
    draw_keys(whites)
    draw_keys(blacks)
    
    return whites, blacks

# =========================
# 5. Función Principal
# =========================

def main():
    print("Iniciando Sistema...")
    model = YOLO(MODEL_PATH)
    
    cap = cv2.VideoCapture(1) 
    if not cap.isOpened():
        print("Error: No cámara.")
        return

    # Iniciar Hilo de Audio
    t_audio = threading.Thread(target=audio_processor)
    t_audio.daemon = True
    t_audio.start()

    # Calcular ROI Estático UNA VEZ (80% ancho, centrado abajo)
    ret, frame = cap.read()
    if not ret: return
    H, W, _ = frame.shape
    
    rw = int(W * STATIC_ROI_RATIO)
    rh = int(H * 0.35) 
    rx = int((W - rw) / 2)
    ry = int(H - rh - 50) # 50px de margen inferior
    
    # Generar layout lógico estático
    whites_layout, blacks_layout = generate_keyboard_layout(rx, ry, rw, rh, BLACK_H_RATIO)

    while True:
        ok, frame = cap.read()
        if not ok: break
        
        # Copia de notas de audio (Thread Safe)
        with AUDIO_LOCK:
            current_audio_notes = list(PLAYED_NOTES_AUDIO)

        detected_visual_notes = set()

        # 1. Dibujar Guía y Teclado
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (200, 200, 200), 2)
        cv2.putText(frame, "Alinea Piano C2-B6", (rx, ry-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

        # 2. Detección de Manos
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_res = HANDS.process(frame_rgb)
        
        if mp_res.multi_hand_landmarks:
            for hand_lms in mp_res.multi_hand_landmarks:
                for tip_id in TIP_LANDMARKS:
                    lm = hand_lms.landmark[tip_id]
                    fx, fy = int(lm.x * W), int(lm.y * H)
                    
                    # Checar tecla presionada
                    note = check_key_press(fx, fy, whites_layout, blacks_layout)
                    
                    # Dibujar dedo
                    col_dot = (0, 255, 0)
                    if note: 
                        detected_visual_notes.add(note)
                        col_dot = (0, 0, 255)
                        
                        # LOGICA DE REGISTRO (Validación Cruzada)
                        if note in current_audio_notes:
                            curr_t = time.time()
                            if note not in LAST_PRESS_TIME or (curr_t - LAST_PRESS_TIME[note] > DB_THRESHOLD_SEC):
                                SEQUENCE_OF_NOTES.append(note)
                                LAST_PRESS_TIME[note] = curr_t
                                print(f"¡Nota Registrada!: {note}")

                    cv2.circle(frame, (fx, fy), 8, col_dot, -1)

        # 3. Dibujar Teclado con Resaltado
        draw_keyboard(frame, rx, ry, rw, rh, BLACK_H_RATIO, 
                      highlighted_visual=list(detected_visual_notes), 
                      highlighted_audio=current_audio_notes)

        # 4. UI Texto
        txt_seq = "Seq: " + ", ".join(SEQUENCE_OF_NOTES[-6:])
        cv2.putText(frame, txt_seq, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Piano Vision AI (C2-B6)", frame)
        if cv2.waitKey(1) & 0xFF == 27: break

    cap.release()
    cv2.destroyAllWindows()
    print("Secuencia final:", SEQUENCE_OF_NOTES)

if __name__ == "__main__":
    main()