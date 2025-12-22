import numpy as np

def aleatorisar_individuo(min_val, max_val):
    return np.random.randint(min_val, max_val + 1)

def cant_bits(num):
    return len(bin(num)) - 2

def binario(num, bits):
    return format(num, f'0{bits}b')

def decode_bin_to_value(binario_str, min_val, max_val):
    bits = len(binario_str)
    bin_val = int(binario_str, 2)
    return min_val + round(bin_val * (max_val - min_val) / (2**bits - 1))

# Función a minimizar
def fitness(x):
    return (x - 5) ** 2

# seleccion por torneo (k=2)
def seleccion_torneo(poblacion_bin, poblacion_val, fitness_pob, k=2):
    seleccionados = []
    for _ in range(len(poblacion_bin)):
        idx = np.random.choice(len(poblacion_bin), k, replace=False)
        mejor = idx[np.argmin([fitness_pob[i] for i in idx])]
        seleccionados.append(poblacion_bin[mejor])
    return seleccionados

def algoritmo_genetico_min(min_val,max_val,poblacion=6,prob_cruce=0.8,prob_mutacion=0.02,generaciones=50):
    bits = 5
    poblacion_val = []
    poblacion_bin = []
    fitness_pob = []

    print("POBLACIÓN INICIAL")
    for i in range(poblacion):
        ind = aleatorisar_individuo(min_val, max_val)
        bin_ind = binario(ind, bits)
        poblacion_val.append(ind)
        poblacion_bin.append(bin_ind)
        fitness_pob.append(fitness(ind))
        print(f"Ind {i+1}: x={ind} bin={bin_ind} f(x)={fitness(ind)}")

    print("--------------------------------")

    
    for gen in range(generaciones):
        # Selección por torneo
        padres = seleccion_torneo(
            poblacion_bin,
            poblacion_val,
            fitness_pob,
            k=2
        )

        # Cruce a dos puntos
        hijos = []
        for i in range(0, poblacion, 2):
            p1 = padres[i]
            p2 = padres[i+1] if i+1 < poblacion else padres[0]

            if np.random.rand() < prob_cruce:
                c1, c2 = sorted(np.random.choice(range(1, bits), 2, replace=False))
                h1 = p1[:c1] + p2[c1:c2] + p1[c2:]
                h2 = p2[:c1] + p1[c1:c2] + p2[c2:]
            else:
                h1, h2 = p1, p2

            hijos.extend([h1, h2])

        hijos = hijos[:poblacion]

        # Mutación
        hijos_mutados = []
        for h in hijos:
            h_list = list(h)
            for j in range(bits):
                if np.random.rand() < prob_mutacion:
                    h_list[j] = '1' if h_list[j] == '0' else '0'
            hijos_mutados.append(''.join(h_list))

        print(f"Generación {gen+1} hijos mutados: {hijos_mutados}")

        # Decodificación y fitness
        nueva_val = []
        nueva_bin = []
        nueva_fit = []

        for hb in hijos_mutados:
            val = decode_bin_to_value(hb, min_val, max_val)
            nueva_val.append(val)
            nueva_bin.append(binario(val, bits))
            nueva_fit.append(fitness(val))

        
        mejor_idx = np.argmin(fitness_pob)
        peor_idx = np.argmax(nueva_fit)

        if fitness_pob[mejor_idx] < nueva_fit[peor_idx]:
            nueva_val[peor_idx] = poblacion_val[mejor_idx]
            nueva_bin[peor_idx] = poblacion_bin[mejor_idx]
            nueva_fit[peor_idx] = fitness_pob[mejor_idx]

        poblacion_val = nueva_val
        poblacion_bin = nueva_bin
        fitness_pob = nueva_fit

        # Evaluación por generación
        best_idx = np.argmin(fitness_pob)
        print(
            f"Gen {gen+1}: Mejor x={poblacion_val[best_idx]} "
            f"f(x)={fitness_pob[best_idx]}"
        )

    best_idx = np.argmin(fitness_pob)
    print("--------------------------------")
    print(
        f"Resultado final: Mejor x={poblacion_val[best_idx]} "
        f"f(x)={fitness_pob[best_idx]}"
    )

algoritmo_genetico_min(min_val=0,max_val=31,poblacion=6,prob_cruce=0.8,prob_mutacion=0.02,generaciones=50)