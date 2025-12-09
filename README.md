````markdown
# 🎹 Mapeo de teclas de piano con YOLO

Este repositorio contiene los recursos y scripts para detectar y mapear teclas de piano usando **modelos YOLO** y **visión por computadora en Python**.  
La idea general es: a partir de una imagen o video de un teclado, el modelo detecta las teclas y el script dibuja el overlay con las detecciones sobre el piano.

---

## 🧠 Objetivo del proyecto

- Detectar teclas de piano en imágenes o video usando modelos YOLO entrenados para este dominio.
- Generar un **overlay visual** con las detecciones (bounding boxes) sobre el teclado.
- Contar con un **dataset etiquetado** de teclas de piano que sirva para entrenamiento y experimentación.

---

## 🗂 Estructura del repositorio

- `yolo_piano_overlay.py`  
  Script principal en Python que carga el modelo YOLO y genera el overlay de detecciones sobre la imagen o video del piano.

- `yolo11n.pt`  
- `yolov8n.pt`  
  Pesos pre-entrenados de modelos YOLO utilizados como base o referencia.

- `piano3.v1i.yolov8.zip`  
  Archivo comprimido con un conjunto de datos y configuración de entrenamiento para YOLO.

- `Piano_Dataset/`  
- `dataset_piano/`  
  Carpeta(s) con imágenes y anotaciones del dataset de teclas de piano.

- `runs/detect/`  
  Resultados de ejecuciones previas, como imágenes procesadas con bounding boxes.

---

## 💻 Requisitos

- **Python 3.10+**  
- Librerías principales:
  - `ultralytics`
  - `opencv-python`
  - `numpy`
  - `torch`

Instalación:

```bash
pip install ultralytics opencv-python numpy torch
````

Opcionalmente, crear un entorno virtual:

```bash
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows
```

---

## 🚀 Uso básico

1. **Clonar el repositorio**

```bash
git clone https://github.com/angx7/mapeo_de_teclas.git
cd mapeo_de_teclas
```

2. **Instalar dependencias**
   (ver sección de requisitos).

3. **Configurar rutas en `yolo_piano_overlay.py`:**

   * Ruta al modelo (`yolo11n.pt` o `yolov8n.pt`).
   * Fuente de entrada (webcam, imagen o video).

4. **Ejecutar el script**

```bash
python yolo_piano_overlay.py
```

Según la configuración, el script puede:

* Mostrar detecciones en tiempo real desde la webcam.
* Procesar imágenes o videos y guardar resultados en `runs/detect/`.

---

## 🏋️‍♂️ Entrenamiento (opcional)

1. Descomprime `piano3.v1i.yolov8.zip` en una carpeta como `Piano_Dataset/`.
2. Asegúrate de tener `ultralytics` instalado.
3. Entrena usando la CLI:

```bash
yolo detect train \
  data=./Piano_Dataset/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=640
```

Ajusta parámetros según tus necesidades.

---

## 📚 Contexto académico

Este proyecto puede utilizarse en cursos de:

* Procesamiento digital de imágenes
* Visión por computadora
* Detección de objetos
* Proyectos relacionados con análisis musical o interfaces inteligentes

---

## 👤 Autores

Desarrollado por:

* Angel Alejandro Becerra Rojas [@angx7](https://github.com/angx7)
* Christian Axel Moreno Flores [@Kuripipeer](https://github.com/kuripipeer)
* Abraham Rodríguez Contreras [@bardodepacotilla2912](https://github.com/bardodepacotilla2912)
* Sergio Ernesto Rosas Ducoing [@SergioErnestoRosasDucoing](https://github.com/SergioErnestoRosasDucoing)
* Héctor Javier Adrián Zaragoza [@TachyonSlash](https://github.com/TachyonSlash)

```

Si quieres, también te genero una versión con badges (Python, YOLO, licencia, estado del repo…), o una versión más formal para entrega escolar.
```
