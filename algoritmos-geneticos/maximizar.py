# import pandas as pd
import numpy as np


def aleatorisar_individuo(min,max): #generar un numero aleatorio entre min y max (inclusive)
    return np.random.randint(min, max+1)

def cant_bits(num): #hallar la cantidad de bits necesarios para representar un numero
    return len(bin(num))-2  

def binario(num, bits):
    return format(num, '0{}b'.format(bits))  # Convertir a binario con padding a 'bits' longitud

def fitness(x):
    return x**2

#prob para que salga el individuo haciendo pesos 
def probabilidad(fitness_individuo, fitness_total):
    return fitness_individuo / fitness_total 

def calcular_valor_binario(binario_str):
    return int(binario_str, 2)

def decode_bin_to_value(binario_str, min_val, max_val):
    """Mapea la cadena binaria al dominio [min_val, max_val] proporcionalmente."""
    bits = len(binario_str)
    bin_val = int(binario_str, 2)
    return min_val + round(bin_val * (max_val - min_val) / (2**bits - 1))

#quiero hacer un algoritomo genetico para optimizar una funcion matematica
def main(min_val, max_val, poblacion, probabilidad_cruce, probabilidad_mutacion, generaciones=50):
    # codificación fija en bits
    codificacion = cant_bits(max_val)
    print("valor maximo:", fitness(max_val))

    # POBLACION INICIAL
    poblacion_actual = []
    poblacion_actual_binario = []
    fitness_poblacion = []

    for i in range(poblacion):
        individuo = aleatorisar_individuo(min_val, max_val)
        individuo_binario = binario(individuo, codificacion)
        poblacion_actual.append(individuo)
        poblacion_actual_binario.append(individuo_binario)
        fitness_individuo = fitness(individuo)
        fitness_poblacion.append(fitness_individuo)
        print("individuo:", individuo, "binario:", individuo_binario, "fitness:", fitness_individuo)

    print("--------------------------------")

    # BUCLE DE GENERACIONES
    for gen in range(generaciones):
        total_fitness = sum(fitness_poblacion)
        if total_fitness == 0:
            probabilidades_individuos = [1.0 / poblacion] * poblacion
        else:
            probabilidades_individuos = [f / total_fitness for f in fitness_poblacion]

        # Selección por ruleta (con reemplazo)
        padres = np.random.choice(poblacion_actual_binario, size=poblacion, replace=True, p=probabilidades_individuos)
        padres = [str(p) for p in padres]

        # Cruce (un punto) y mutación
        hijos = []
        for i in range(0, poblacion, 2):
            padre1 = padres[i]
            padre2 = padres[i+1] if i+1 < poblacion else padres[0]
            if np.random.rand() < probabilidad_cruce:
                punto_cruce = np.random.randint(1, codificacion)
                hijo1 = padre1[:punto_cruce] + padre2[punto_cruce:]
                hijo2 = padre2[:punto_cruce] + padre1[punto_cruce:]
            else:
                hijo1, hijo2 = padre1, padre2
            hijos.append(hijo1)
            hijos.append(hijo2)
        hijos = hijos[:poblacion]

        hijos_mutados = []
        for hijo in hijos:
            hijo_list = list(hijo)
            for j in range(len(hijo_list)):
                if np.random.rand() < probabilidad_mutacion:
                    hijo_list[j] = '1' if hijo_list[j] == '0' else '0'
            hijos_mutados.append(''.join(hijo_list))

        # Decodificar hijos y calcular fitness
        nueva_poblacion = []
        nueva_poblacion_bin = []
        nueva_fitness = []
        for hb in hijos_mutados:
            valor = decode_bin_to_value(hb, min_val, max_val)
            nueva_poblacion.append(valor)
            nueva_poblacion_bin.append(binario(valor, codificacion))
            nueva_fitness.append(fitness(valor))

        # Elitismo: conservar el mejor individuo si es mejor que el peor hijo
        mejor_idx = int(np.argmax(fitness_poblacion))
        mejor_individuo = poblacion_actual[mejor_idx]
        peor_idx = int(np.argmin(nueva_fitness))
        if fitness(mejor_individuo) > nueva_fitness[peor_idx]:
            nueva_poblacion[peor_idx] = mejor_individuo
            nueva_poblacion_bin[peor_idx] = binario(mejor_individuo, codificacion)
            nueva_fitness[peor_idx] = fitness(mejor_individuo)

        poblacion_actual = nueva_poblacion
        poblacion_actual_binario = nueva_poblacion_bin
        fitness_poblacion = nueva_fitness

        # Mostrar progreso cada cierta cantidad de generaciones
        if gen % max(1, generaciones // 10) == 0 or gen == generaciones - 1:
            best_val = poblacion_actual[int(np.argmax(fitness_poblacion))]
            best_fit = max(fitness_poblacion)
            print(f"Gen {gen+1}: mejor individuo: {best_val} fitness: {best_fit}")

    # Resultado final
    mejor_idx = int(np.argmax(fitness_poblacion))
    print("--------------------------------")
    print("Mejor individuo final:", poblacion_actual[mejor_idx], "binario:", poblacion_actual_binario[mejor_idx], "fitness:", fitness_poblacion[mejor_idx])





dominio = [0,31]
codificacion = cant_bits(dominio[1])
poblacion = 4
probabilidad_cruce = 1.0
probabilidad_mutacion = 0.05

main(dominio[0], dominio[1], poblacion, probabilidad_cruce, probabilidad_mutacion)