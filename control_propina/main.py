"""Sistema difuso para calcular propinas.

Este script crea un sistema de inferencia difusa simple que estima
el porcentaje de propina (0–25) según dos entradas en escala 0–10:
'servicio' y 'comida'.

He añadido comentarios en español con tono natural, validación básica
de entradas y una forma más clara de ejecutar/visualizar el ejemplo.
"""

from typing import Optional, Sequence
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


class SistemaDifusoPropinas:
    """Clase que encapsula el sistema difuso para propinas.

    Notas:
    - Las entradas 'servicio' y 'comida' están en [0, 10].
    - La salida 'propina' está en [0, 25] (porcentaje).
    """

    def __init__(self) -> None:
        # Universo de discurso: valores discretos usados por skfuzzy
        self.servicio = ctrl.Antecedent(np.arange(0, 11, 1), 'servicio')
        self.comida = ctrl.Antecedent(np.arange(0, 11, 1), 'comida')
        self.propina = ctrl.Consequent(np.arange(0, 26, 1), 'propina')

        # Aquí guardaremos la simulación (se crea con las reglas)
        self.simulador: Optional[ctrl.ControlSystemSimulation] = None

    def configurar_conjuntos(self) -> None:
        """Define funciones de membresía para entradas y salida.

        Comentario informal: uso triángulos porque suelen ser suficientes
        para ejemplos didácticos; si quieres mayor precisión podrías usar
        gausianas o más conjuntos.
        """
        # Entradas: malo / regular / bueno
        for variable in (self.servicio, self.comida):
            # "malo" está centrado en 0 y decrece hacia 5
            variable['malo'] = fuzz.trimf(variable.universe, [0, 0, 5])
            # "regular" cubre valores medios
            variable['regular'] = fuzz.trimf(variable.universe, [3, 6, 8])
            # "bueno" favorece valores altos
            variable['bueno'] = fuzz.trimf(variable.universe, [6, 8, 10])

        # Salida: propina baja / media / alta
        self.propina['baja'] = fuzz.trimf(self.propina.universe, [0, 5, 10])
        self.propina['media'] = fuzz.trimf(self.propina.universe, [8, 12.5, 17])
        self.propina['alta'] = fuzz.trimf(self.propina.universe, [15, 20, 25])

    def crear_motor_inferencia(self) -> None:
        """Construye el conjunto de reglas y prepara la simulación.

        Notas en lenguaje natural:
        - Si el servicio o la comida son "malos" aplicamos propina baja.
        - Servicio regular da propina media (es una regla simplificada).
        - Sólo cuando ambos (servicio y comida) son buenos damos propina alta.
        """
        reglas = [
            ctrl.Rule(self.servicio['malo'] | self.comida['malo'], self.propina['baja']),
            ctrl.Rule(self.servicio['regular'], self.propina['media']),
            ctrl.Rule(self.servicio['bueno'] & self.comida['bueno'], self.propina['alta']),
            ctrl.Rule(self.servicio['bueno'] & self.comida['regular'], self.propina['media'])
        ]

        sistema_control = ctrl.ControlSystem(reglas)
        self.simulador = ctrl.ControlSystemSimulation(sistema_control)

    @staticmethod
    def _validar_entrada(valor: float, nombre: str) -> float:
        """Verifica que el valor esté en el rango [0, 10].

        Si está fuera, lo ajusta (clamp) y devuelve el valor corregido, para
        evitar que el sistema falle por entradas inválidas.
        """
        if valor < 0:
            # Comentario humano: a veces la gente mete cero o negativos por error
            return 0.0
        if valor > 10:
            # Y si ingresaron por encima del rango, lo limitamos a 10
            return 10.0
        return float(valor)

    def calcular_propina(self, val_servicio: float, val_comida: float) -> float:
        """Calcula y retorna la propina (desfuzzificada).

        Hacemos validación básica antes de asignar entradas al simulador.
        """
        if self.simulador is None:
            raise RuntimeError('El motor de inferencia no está creado. Llame a crear_motor_inferencia() primero.')

        # Validación con mensajes implícitos y ajuste si es necesario
        val_servicio = self._validar_entrada(val_servicio, 'servicio')
        val_comida = self._validar_entrada(val_comida, 'comida')

        # Asignamos las entradas al modelo
        self.simulador.input['servicio'] = val_servicio
        self.simulador.input['comida'] = val_comida

        # Ejecutamos el motor (desfuzzificación por defecto: centroide)
        self.simulador.compute()

        # Valor numérico de la propina (porcentaje)
        return float(self.simulador.output['propina'])

    def graficar(self, show: bool = True) -> None:
        """Muestra las funciones de membresía y, opcionalmente, abre las ventanas.

        Parámetro `show`: si es True llama a plt.show() para bloquear hasta que
        el usuario cierre las ventanas; si es False solo prepara las figuras.
        """
        # Mostramos cómo están definidas las membresías
        self.servicio.view()
        self.comida.view()
        # Para la salida mostramos también el resultado actual si existe
        if self.simulador is not None:
            self.propina.view(sim=self.simulador)
        else:
            self.propina.view()

        if show:
            # Esto abre las figuras y bloquea hasta cerrarlas
            plt.show()


def imprimir_resultados(servicio: float, comida: float, propina: float) -> None:
    """Auxiliar para imprimir resultados de forma clara (tono humano)."""
    print('-' * 40)
    print('Resumen:')
    print(f' - Servicio: {servicio:.1f} / 10')
    print(f' - Comida:   {comida:.1f} / 10')
    print(f' - Propina estimada: {propina:.2f}%')
    print('-' * 40)


if __name__ == '__main__':
    # Ejecución de ejemplo: instanciamos y probamos algunos casos
    modelo = SistemaDifusoPropinas()
    modelo.configurar_conjuntos()
    modelo.crear_motor_inferencia()

    muestras: Sequence[tuple[float, float]] = [
        (7.0, 8.0),   # caso razonable: servicio y comida buenos
        (2.0, 4.0),   # servicio malo o regular
        (9.5, 9.0),   # casi perfecto
        (12.0, -3.0), # entradas fuera de rango (serán corregidas)
    ]

    # Evaluamos y mostramos resultados; no pausamos la ejecución.
    for s_val, c_val in muestras:
        prop = modelo.calcular_propina(s_val, c_val)
        imprimir_resultados(s_val, c_val, prop)

    # Mostrar gráficos al final (cierra las ventanas para continuar)
    modelo.graficar(show=True)
