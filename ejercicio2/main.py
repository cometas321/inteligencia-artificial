from PIL import Image
import time

#mostrar los colores promedio de los segmentos que tienen fragmentos reales y tambien quieri que los colores que se parescan a blanco los imprima como blanco
def color_a_blanco(color):
    if color[0] > 200 and color[1] > 200 and color[2] > 200:
        return (255, 255, 255)
    return color


#verificar si el color es primario
def verificar_color(color):
    color_primeros = {
        "rojo": (255, 0, 0),
        "verde": (0, 255, 0),
        "azul": (0, 0, 255),
    }
    # Calcular la distancia euclidiana al color primario más cercano
    distancias = {nombre: sum((c1 - c2) ** 2 for c1, c2 in zip(color, rgb)) for nombre, rgb in color_primeros.items()}
    color_mas_cercano = min(distancias, key=distancias.get)
    return color_mas_cercano

inicio = time.time()
# Cargar la imagen
imagen = Image.open("img.bmp")
#tamaño de segmento
tamano_segmento = 30
# Obtener dimensiones
ancho, alto = imagen.size

# Mostrar dimensiones
print("Dimensiones de la imagen:")
print(f"Ancho: {ancho} píxeles")
print(f"Alto: {alto} píxeles")

#######################################3
# segmentar la imagen en segmentos de 30x30 píxeles sin hacer un blucle puro imagenes 
can_ancho = ancho // tamano_segmento
can_alto = alto // tamano_segmento

# Calcular el número de segmentos
if ancho % tamano_segmento != 0:
    can_ancho += 1
if alto % tamano_segmento != 0:
    can_alto += 1

print(f"\nCantidad de segmentos: {can_ancho} x {can_alto} = {can_ancho * can_alto}")

########################################
# recorrer los segmentos y obtener e imprimir sus colores en rgb y obtener e imprimir su área
#cada segmento quiero que lo conviertas en en 1 o 0 dependiendo si en el area del segmeto hay o no algun fragmento que tenga la imagen real y mostrarlo en una matriz de numeros
########################################
#0 no existe ningún fragmento de la imagen real
#1 existe algún fragmento de la imagen real
matriz_segmentos = []
color_prom_impr= []

for i in range(can_ancho):
    fila_segmentos = []
    for j in range(can_alto):
        # Calcular las coordenadas del segmento
        x1 = i * tamano_segmento
        y1 = j * tamano_segmento
        x2 = min(x1 + tamano_segmento, ancho)
        y2 = min(y1 + tamano_segmento, alto)

        # Obtener el segmento de la imagen
        segmento = imagen.crop((x1, y1, x2, y2))

        # Obtener el color promedio del segmento
        color_promedio = segmento.resize((1, 1)).getpixel((0, 0))

        # Calcular el área del segmento
        area_segmento = (x2 - x1) * (y2 - y1)

        # Imprimir el color promedio y el área del segmento
        print(f"Segmento ({i}, {j}): Color RGB: {color_promedio}, Área: {area_segmento} píxeles")

        # Convertir los colores promedio a blanco si son similares al blanco
        color_promedio = color_a_blanco(color_promedio)  

        # Verificar si el segmento tiene algun fragmento que sea diferente al color de fondo
        color_fondo = (255, 255, 255) # Asumiendo que el color de fondo es blanco
        pixels = segmento.getdata()

        tiene_fragmento = any(pixel != color_fondo for pixel in pixels)
        # Agregar 1 si hay un fragmento real, 0 si no
        if tiene_fragmento:
            fila_segmentos.append(1)
            color_prom_impr.append(color_promedio)
        else:
            fila_segmentos.append(0)

    matriz_segmentos.append(fila_segmentos)

# Imprimir la matriz de segmentos
print("\nMatriz de segmentos (1 = fragmento real, 0 = sin fragmento real):")
for fila in matriz_segmentos:
    print(fila)

#quiero imprimir los colores promedio de los segmentos que tienen fragmentos reales en rgb y el nombre del color si es primario
print("\nColores promedio de los segmentos con fragmentos reales:")
for color in color_prom_impr:
    nombre_color = verificar_color(color)
    print(f"Color RGB: {color}, Nombre: {nombre_color}")
######################3
#tiempo de ejecución
################
fin = time.time()

print(f"\nTiempo total de ejecución: {fin - inicio:.2f} segundos") 


