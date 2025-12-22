import numpy as np
import matplotlib.pyplot as plt

class RBFRegressor:
    """Regresor basado en funciones de base radial (RBF).

    Esta implementación es sencilla y didáctica, pensada para ser clara y "humanizada".

    Parámetros
    ----------
    centers : array-like
        Coordenadas (en el eje X) de los centros RBF.
    sigma : float, opcional
        Ancho (desviación estándar) de las RBF. Valor por defecto: 1.5.
    reg_lambda : float, opcional
        Término de regularización (pequeño) para estabilidad numérica. Por defecto 1e-8.
    """

    def __init__(self, centers, sigma: float = 1.5, reg_lambda: float = 1e-8):
        self.centers = np.asarray(centers, dtype=float)
        self.sigma = float(sigma)
        self.reg_lambda = float(reg_lambda)
        self.weights = None

    def _calculate_phi(self, X: np.ndarray) -> np.ndarray:
        """Calcula la matriz de diseño Phi para las entradas X.

        Acepta X como array 1D o como escalares (convierte internamente a array).
        Se aprovecha de la vectorización de NumPy para calcular las distancias
        y aplicar la función gaussiana.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 0:
            X = X.reshape(1)
        # Distancias: (N, 1) - (1, M) -> (N, M)
        distances = X[:, np.newaxis] - self.centers[np.newaxis, :]
        return np.exp(-(distances**2) / (2 * (self.sigma**2)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RBFRegressor":
        """Entrena el regresor calculando los pesos.

        Usa pseudo-inversa con un pequeño término de regularización para
        mejorar la estabilidad numérica cuando la matriz Phi es cercana
        a ser singular.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 1 or y.ndim != 1:
            raise ValueError("X e y deben ser vectores 1D")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X y y deben tener la misma longitud")

        Phi = self._calculate_phi(X)
        # Regularización Tikhonov pequeña: Phi^T Phi + lambda I
        # Resolvemos por pseudo inversa con regularización para estabilidad
        A = Phi.T.dot(Phi) + self.reg_lambda * np.eye(Phi.shape[1])
        self.weights = np.linalg.solve(A, Phi.T.dot(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Devuelve la predicción para X.

        X puede ser escalar o array; la función devuelve siempre un array.
        """
        if self.weights is None:
            raise RuntimeError("El modelo no está entrenado. Llama a `fit` primero.")
        Phi = self._calculate_phi(X)
        return Phi.dot(self.weights)

# --- CONFIGURACIÓN Y DATOS ---
X_train = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
y_train = np.array([0.00, 0.48, 0.84, 1.00, 0.91, 0.60, 0.14, -0.35, -0.76, -0.98, -0.96, -0.71, -0.28])
rbf_centers = [0.0, 1.5, 3.0, 4.5, 6.0]

# --- PROCESO DE ENTRENAMIENTO, INTERFAZ Y VISUALIZACIÓN ---
import argparse


def main():
    parser = argparse.ArgumentParser(description='Ejemplo humanizado de RBFRegressor')
    parser.add_argument('--x', type=float, default=2.0, help='Valor de x para consultar la predicción (por defecto 2.0)')
    parser.add_argument('--sigma', type=float, default=1.5, help='Valor de sigma para las RBF (por defecto 1.5)')
    parser.add_argument('--save', type=str, default=None, help='Ruta para guardar la figura (opcional)')
    args = parser.parse_args()

    # Entrenar con los datos configurados
    model = RBFRegressor(centers=rbf_centers, sigma=args.sigma)
    model.fit(X_train, y_train)

    # Predicción sobre un malla fina para graficar
    X_test = np.linspace(0, 6.0, 200)
    y_pred = model.predict(X_test)

    # Predicción específica (valor consultado por usuario)
    val_x = np.array([args.x])
    prediction_val = model.predict(val_x)[0]

    # Mensajes 'humanizados' en español
    print('\n🔧 Modelo entrenado con los siguientes parámetros:')
    print(f'  - Centros: {model.centers.tolist()}')
    print(f'  - Sigma: {model.sigma:.3f}')
    print('\n📈 Pesos calculados (w):')
    for i, w in enumerate(model.weights):
        print(f'  w[{i}] (centro={model.centers[i]:.3f}) = {w:.6f}')

    print(f"\n🔎 Predicción en x = {args.x:.3f}: {prediction_val:.6f}\n")

    # --- Visualización mejorada ---
    plt.figure(figsize=(11, 5))
    plt.plot(X_test, np.sin(X_test), 'g--', alpha=0.5, label='Seno Real (Referencia)')
    plt.plot(X_test, y_pred, 'r-', linewidth=2, label='Modelo RBF (Réplica)')

    # Puntos de entrenamiento
    plt.scatter(X_train, y_train, color='blue', s=40, label='Datos de Entrenamiento', zorder=3)

    # Ubicación de centros como líneas verticales etiquetadas
    for i, c in enumerate(model.centers):
        plt.axvline(x=c, color='black', linestyle=':', alpha=0.7)
        plt.text(c, plt.ylim()[1]*0.9, f'c{i}={c:.2f}', rotation=90, verticalalignment='top', horizontalalignment='right', fontsize=8)

    # Anotar la predicción solicitada
    plt.scatter([args.x], [prediction_val], color='magenta', s=80, zorder=4, label=f'Predicción en x={args.x:.2f}')
    plt.annotate(f'{prediction_val:.4f}', xy=(args.x, prediction_val), xytext=(args.x+0.2, prediction_val),
                 arrowprops=dict(arrowstyle='->', color='magenta'))

    plt.title('Aproximación con Red de Funciones de Base Radial (RBF)')
    plt.xlabel('Eje X')
    plt.ylabel('f(x)')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)

    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f'💾 Figura guardada en: {args.save}')

    plt.show()


if __name__ == '__main__':
    main()