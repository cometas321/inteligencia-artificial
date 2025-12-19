import time
from PIL import Image, ImageDraw
import numpy as np

# ----------------------------------------------
# FUNCIONES AUXILIARES
# ----------------------------------------------

def color_a_blanco(color, umbral=240):
    """Convierte colores cercanos a blanco en blanco puro."""
    r, g, b = color
    if r > umbral and g > umbral and b > umbral:
        return (255, 255, 255)
    return color


def chaikin(points, iterations=5):
    """Algoritmo Chaikin para suavizar y completar curvas."""
    for _ in range(iterations):
        new_points = []
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i + 1]

            Q = (0.75*p1[0] + 0.25*p2[0], 0.75*p1[1] + 0.25*p2[1])
            R = (0.25*p1[0] + 0.75*p2[0], 0.25*p1[1] + 0.75*p2[1])

            new_points.extend([Q, R])
        points = new_points
    return points


# ----------------------------------------------
# INICIO DEL PROGRAMA
# ----------------------------------------------

inicio = time.time()

# Cargar imagen
imagen = Image.open("img.bmp")
ancho, alto = imagen.size

print("Dimensiones:", ancho, "x", alto)

tamano_segmento = 30

can_ancho = (ancho + tamano_segmento - 1) // tamano_segmento
can_alto = (alto + tamano_segmento - 1) // tamano_segmento

print(f"Cantidad de segmentos: {can_ancho} x {can_alto} = {can_ancho * can_alto}")

matriz_segmentos = []
puntos_linea = []  # <<< AQUÍ guardaremos coordenadas reales del trazo

# ----------------------------------------------
# RECORRER SEGMENTOS PARA DETECTAR TRAZO
# ----------------------------------------------

for i in range(can_ancho):
    fila_segmentos = []
    for j in range(can_alto):

        x1 = i * tamano_segmento
        y1 = j * tamano_segmento
        x2 = min(x1 + tamano_segmento, ancho)
        y2 = min(y1 + tamano_segmento, alto)

        segmento = imagen.crop((x1, y1, x2, y2))

        # Detectar si hay fragmento distinto de blanco
        color_fondo = (255, 255, 255)
        pixels = segmento.getdata()
        tiene_fragmento = any(pixel != color_fondo for pixel in pixels)

        if tiene_fragmento:
            fila_segmentos.append(1)

            # EXTRAER PIXELES DE LA LÍNEA (más preciso que tu matriz)
            for py in range(y1, y2):
                for px in range(x1, x2):
                    if imagen.getpixel((px, py)) != (255, 255, 255):
                        puntos_linea.append((px, py))

        else:
            fila_segmentos.append(0)

    matriz_segmentos.append(fila_segmentos)

print("\nPuntos detectados en el trazo:", len(puntos_linea))

# ----------------------------------------------
# ORDENAR PUNTOS Y RECONSTRUIR CON CHAIKIN
# ----------------------------------------------

if not puntos_linea:
    print("No se detectó línea en la imagen.")
    exit()

# Ordenamos por X (funciona bien para trazos suaves)
puntos_linea = sorted(puntos_linea, key=lambda p: p[0])

# Aplicar Chaikin para suavizar/completar
curva = chaikin(puntos_linea, iterations=5)
print("Puntos generados por Chaikin:", len(curva))

# ----------------------------------------------
# DIBUJAR CURVA RESTAURADA
# ----------------------------------------------

img_restaurada = imagen.copy()
draw = ImageDraw.Draw(img_restaurada)

for i in range(len(curva) - 1):
    draw.line([curva[i], curva[i+1]], fill="black", width=3)

img_restaurada.save("imagen_restaurada.png")

# ----------------------------------------------
# FIN
# ----------------------------------------------

print("\nTiempo total:", time.time() - inicio, "segundos")
print("Imagen restaurada guardada como 'imagen_restaurada.png'")
