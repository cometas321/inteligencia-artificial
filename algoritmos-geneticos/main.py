# import pandas as pd
import numpy as np


def aleatorisar_individuo(min,max): #generar un numero aleatorio entre min y max
    return np.random.randint(min, max)

def cant_bits(num): #hallar la cantidad de bits necesarios para representar un numero
    return len(bin(num))-2  

def binario(num):
    return bin(num)[2:]  # Convertir a binario y eliminar el prefijo '0b'

def fitness(x):
    return x**2

#prob para que salga el individuo haciendo pesos 
def probabilidad(fitness_individuo, fitness_total):
    return fitness_individuo / fitness_total    

#quiero hacer un algoritomo genetico para optimizar una funcion matematica
def main(min, max, poblacion, probabilidad_cruce, probabilidad_mutacion):
    poblacion_actual = []
    poblacion_actual_binario = []
    fitness_poblacion = []
    probabilidades_individuos = []

    # POBLACION INICIAL
    for i in range(poblacion):
        individuo = aleatorisar_individuo(min, max)
        individuo_binario = binario(individuo)
        poblacion_actual.append(individuo)
        poblacion_actual_binario.append(individuo_binario)
        fitness_individuo = fitness(individuo)
        fitness_poblacion.append(fitness_individuo)

        print("individuo:", individuo, "binario:", individuo_binario, "fitness:", fitness_individuo)

    print("--------------------------------")

    #SELECCION DE RULETA
    for i in range(poblacion):
        probabilidades_individuos.append(probabilidad(fitness_poblacion[i], sum(fitness_poblacion)))
        print("individuo:", poblacion_actual[i], "binario:", poblacion_actual_binario[i], "fitness:", fitness_poblacion[i], "probabilidad:", probabilidades_individuos[i])

    print("--------------------------------")
    padres = np.random.choice(poblacion_actual_binario,4, p=probabilidades_individuos)
    print("--------------------------------  gaaaa")
    print("padres elegidos:", padres)

    #imprimir la suma del fitness de la poblacion
    print("Suma del fitness de la poblacion:", sum(fitness_poblacion))
    print(padres.describe())
    

    ## CRUCE UN PUNTO

    punto_cruce = np.random.randint(1, codificacion-1)

dominio = [0,31]
codificacion = cant_bits(dominio[1])
poblacion = 4
probabilidad_cruce = 1.0
probabilidad_mutacion = 0.05

main(dominio[0], dominio[1], poblacion, probabilidad_cruce, probabilidad_mutacion)