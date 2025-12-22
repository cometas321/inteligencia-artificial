import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, List
from sklearn.model_selection import train_test_split

# ============================================================================
# FUNCIONES DE ACTIVACIÓN
# ============================================================================

class Activation:
    """Clase con funciones de activación y sus derivadas"""

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    @staticmethod
    def sigmoid_derivative(x):
        s = Activation.sigmoid(x)
        return s * (1 - s)

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x):
        t = np.tanh(x)
        return 1 - t**2

    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)

    @staticmethod
    def leaky_relu_derivative(x, alpha=0.01):
        return np.where(x > 0, 1, alpha)

    @staticmethod
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# ============================================================================
# CAPAS DE LA RED NEURONAL (forward + backward impl.)
# ============================================================================

class ConvLayer:
    """Capa de Convolución 2D con backprop sencillo"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / (kernel_size * kernel_size * in_channels))
        self.bias = np.zeros(out_channels)
        self.input_cache = None
        self.X_padded = None
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)

    def forward(self, x):
        self.input_cache = x
        batch, _, H, W = x.shape
        if self.padding > 0:
            pad = self.padding
            X_padded = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
        else:
            X_padded = x
        self.X_padded = X_padded
        out_h = (H + 2*self.padding - self.kernel_size)//self.stride + 1
        out_w = (W + 2*self.padding - self.kernel_size)//self.stride + 1
        out = np.zeros((batch, self.out_channels, out_h, out_w))
        for b in range(batch):
            for f in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h0 = i*self.stride
                        w0 = j*self.stride
                        region = X_padded[b, :, h0:h0+self.kernel_size, w0:w0+self.kernel_size]
                        out[b,f,i,j] = np.sum(region * self.weights[f]) + self.bias[f]
        return out

    def backward(self, d_out):
        batch, _, out_h, out_w = d_out.shape
        self.grad_weights.fill(0.0)
        self.grad_bias.fill(0.0)
        dX_padded = np.zeros_like(self.X_padded)
        for b in range(batch):
            for f in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h0 = i*self.stride
                        w0 = j*self.stride
                        region = self.X_padded[b, :, h0:h0+self.kernel_size, w0:w0+self.kernel_size]
                        self.grad_weights[f] += d_out[b,f,i,j] * region
                        self.grad_bias[f] += d_out[b,f,i,j]
                        dX_padded[b, :, h0:h0+self.kernel_size, w0:w0+self.kernel_size] += d_out[b,f,i,j] * self.weights[f]
        if self.padding > 0:
            pad = self.padding
            dX = dX_padded[:, :, pad:-pad, pad:-pad]
        else:
            dX = dX_padded
        self.grad_weights /= batch
        self.grad_bias /= batch
        return dX

    def update_params(self, lr):
        self.weights -= lr * self.grad_weights
        self.bias -= lr * self.grad_bias

    def get_params(self):
        return {'weights': self.weights, 'bias': self.bias}

    def set_params(self, params):
        self.weights = params['weights']
        self.bias = params['bias']

    def __repr__(self):
        return f"ConvLayer(in={self.in_channels}, out={self.out_channels}, kernel={self.kernel_size})"


class PoolingLayer:
    """Capa de Pooling (Max o Average) con backward"""
    def __init__(self, pool_size=2, stride=2, mode='max'):
        self.pool_size = pool_size
        self.stride = stride
        self.mode = mode
        self.input_cache = None
        self.mask = None

    def forward(self, x):
        self.input_cache = x
        batch, channels, H, W = x.shape
        out_h = (H - self.pool_size)//self.stride + 1
        out_w = (W - self.pool_size)//self.stride + 1
        out = np.zeros((batch, channels, out_h, out_w))
        self.mask = np.zeros_like(x)
        for b in range(batch):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h0 = i*self.stride
                        w0 = j*self.stride
                        region = x[b,c,h0:h0+self.pool_size, w0:w0+self.pool_size]
                        if self.mode == 'max':
                            val = np.max(region)
                            out[b,c,i,j] = val
                            m = (region == val).astype(float)
                            self.mask[b,c,h0:h0+self.pool_size, w0:w0+self.pool_size] = m
                        else:
                            out[b,c,i,j] = np.mean(region)
        return out

    def backward(self, d_out):
        x = self.input_cache
        batch, channels, H, W = x.shape
        out_h = d_out.shape[2]
        out_w = d_out.shape[3]
        dX = np.zeros_like(x)
        for b in range(batch):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h0 = i*self.stride
                        w0 = j*self.stride
                        if self.mode == 'max':
                            region_mask = self.mask[b,c,h0:h0+self.pool_size, w0:w0+self.pool_size]
                            total = np.sum(region_mask)
                            if total == 0:
                                continue
                            dX[b,c,h0:h0+self.pool_size, w0:w0+self.pool_size] += (d_out[b,c,i,j] * region_mask) / total
                        else:
                            dX[b,c,h0:h0+self.pool_size, w0:w0+self.pool_size] += d_out[b,c,i,j] / (self.pool_size*self.pool_size)
        return dX

    def __repr__(self):
        return f"PoolingLayer(size={self.pool_size}, mode={self.mode})"


class FullyConnectedLayer:
    """Capa Fully Connected (Dense) con backprop"""
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        self.weights = np.random.randn(output_size, input_size) * np.sqrt(2.0 / input_size)
        self.bias = np.zeros(output_size)
        self.input_cache = None
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)

    def forward(self, x):
        self.input_cache = x
        return x.dot(self.weights.T) + self.bias

    def backward(self, d_out):
        batch = d_out.shape[0]
        self.grad_weights = d_out.T.dot(self.input_cache) / batch
        self.grad_bias = np.mean(d_out, axis=0)
        dX = d_out.dot(self.weights)
        return dX

    def update_params(self, lr):
        self.weights -= lr * self.grad_weights
        self.bias -= lr * self.grad_bias

    def get_params(self):
        return {'weights': self.weights, 'bias': self.bias}

    def set_params(self, params):
        self.weights = params['weights']
        self.bias = params['bias']

    def __repr__(self):
        return f"FullyConnectedLayer(in={self.input_size}, out={self.output_size})"


class Flatten:
    """Capa para aplanar tensor 3D a vector"""
    def __init__(self):
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        batch_size = x.shape[0]
        return x.reshape(batch_size, -1)

    def backward(self, d_out):
        return d_out.reshape(self.input_shape)

    def __repr__(self):
        return "Flatten()"


# ============================================================================
# RED CNN COMPLETA (con forward logits + backprop)
# ============================================================================

class SimpleCNN:
    """Red Neuronal Convolucional con backprop para clasificación MNIST"""
    def __init__(self):
        self.layers = [
            ConvLayer(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            PoolingLayer(pool_size=2, stride=2, mode='max'),
            ConvLayer(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            PoolingLayer(pool_size=2, stride=2, mode='max'),
            Flatten(),
            FullyConnectedLayer(input_size=7*7*64, output_size=128),
            FullyConnectedLayer(input_size=128, output_size=10)
        ]

    def forward(self, x):
        out = x
        out = self.layers[0].forward(out)
        out = Activation.relu(out)
        out = self.layers[1].forward(out)
        out = self.layers[2].forward(out)
        out = Activation.relu(out)
        out = self.layers[3].forward(out)
        out = self.layers[4].forward(out)
        out = self.layers[5].forward(out)
        out = Activation.relu(out)
        out = self.layers[6].forward(out)
        return out  # logits

    def predict(self, x):
        logits = self.forward(x)
        probs = Activation.softmax(logits)
        return np.argmax(probs, axis=1), probs

    def backward(self, d_logits):
        d = d_logits
        d = self.layers[6].backward(d)
        # relu after FC1
        fc1 = self.layers[5]
        relu_input = fc1.input_cache.dot(fc1.weights.T) + fc1.bias
        d = d * Activation.relu_derivative(relu_input)
        d = self.layers[5].backward(d)
        d = self.layers[4].backward(d)
        d = self.layers[3].backward(d)
        conv2 = self.layers[2]
        conv2_out = conv2.forward(conv2.input_cache)
        d = d * Activation.relu_derivative(conv2_out)
        d = conv2.backward(d)
        d = self.layers[1].backward(d)
        conv1 = self.layers[0]
        conv1_out = conv1.forward(conv1.input_cache)
        d = d * Activation.relu_derivative(conv1_out)
        d = conv1.backward(d)
        return d

    def update_params(self, lr):
        for layer in self.layers:
            if isinstance(layer, ConvLayer) or isinstance(layer, FullyConnectedLayer):
                layer.update_params(lr)

    def save_weights(self, path):
        params = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, ConvLayer) or isinstance(layer, FullyConnectedLayer):
                params[f'l{i}_weights'] = layer.get_params()['weights']
                params[f'l{i}_bias'] = layer.get_params()['bias']
        np.savez_compressed(path, **params)

    def load_weights(self, path):
        d = np.load(path)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, ConvLayer) or isinstance(layer, FullyConnectedLayer):
                layer.set_params({'weights': d[f'l{i}_weights'], 'bias': d[f'l{i}_bias']})


# ============================================================================
# FUNCIÓN DE PÉRDIDA Y ENTRENADOR
# ============================================================================

def softmax_cross_entropy_with_logits(logits, labels_onehot):
    probs = Activation.softmax(logits)
    batch = logits.shape[0]
    loss = -np.sum(labels_onehot * np.log(np.clip(probs, 1e-12, 1.0))) / batch
    d_logits = (probs - labels_onehot) / batch
    return loss, d_logits


class Trainer:
    def __init__(self, model: SimpleCNN, lr=0.01, batch_size=64):
        self.model = model
        self.lr = lr
        self.batch_size = batch_size

    def train_epoch(self, X, y):
        N = X.shape[0]
        idx = np.arange(N)
        np.random.shuffle(idx)
        losses = []
        for start in range(0, N, self.batch_size):
            batch_idx = idx[start:start+self.batch_size]
            xb = X[batch_idx]
            yb = y[batch_idx]
            logits = self.model.forward(xb)
            loss, d_logits = softmax_cross_entropy_with_logits(logits, yb)
            losses.append(loss)
            self.model.backward(d_logits)
            self.model.update_params(self.lr)
        return np.mean(losses)

    def evaluate(self, X, y):
        logits = self.model.forward(X)
        loss, _ = softmax_cross_entropy_with_logits(logits, y)
        preds = np.argmax(Activation.softmax(logits), axis=1)
        targets = np.argmax(y, axis=1)
        acc = np.mean(preds == targets)
        return loss, acc


# ============================================================================
# UTILIDADES: carga CSV, train/predict
# ============================================================================

DATA_DIR = os.path.dirname(__file__) or '.'
DEFAULT_TRAIN_NAME = 'train.csv'
DEFAULT_TEST_NAME = 'test.csv'
WEIGHTS_PATH = os.path.join(DATA_DIR, 'model_weights.npz')
SUBMISSION_CSV = os.path.join(DATA_DIR, 'submission.csv')
IMG_ROWS, IMG_COLS = 28, 28
NUM_CLASSES = 10


def find_file(filename: str) -> str:
    """Busca `filename` en ubicaciones probables y devuelve la ruta encontrada o lanza FileNotFoundError."""
    candidates = [
        os.path.join(DATA_DIR, filename),
        os.path.join(DATA_DIR, '..', filename),
        os.path.join(DATA_DIR, '..', '..', filename),
        os.path.join(os.getcwd(), filename),
        filename
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"No se encontró '{filename}'. Busqué en: {candidates}")


def load_train(csv_path=None, nrows=None):
    if csv_path is None:
        try:
            csv_path = find_file(DEFAULT_TRAIN_NAME)
        except FileNotFoundError as e:
            raise
    else:
        if not os.path.exists(csv_path):
            csv_path = find_file(csv_path)
    print('Cargando train desde', csv_path)
    df = pd.read_csv(csv_path, nrows=nrows)
    if 'label' not in df.columns:
        raise RuntimeError("`train.csv` expected to contain a 'label' column")
    y = df['label'].values.astype(int)
    X = df.drop('label', axis=1).values.astype(np.float32)
    X = X.reshape(-1, 1, IMG_ROWS, IMG_COLS) / 255.0
    y_oh = np.zeros((y.shape[0], NUM_CLASSES), dtype=np.float32)
    y_oh[np.arange(y.shape[0]), y] = 1.0
    return X, y_oh


def load_test(csv_path=None):
    if csv_path is None:
        csv_path = find_file(DEFAULT_TEST_NAME)
    else:
        if not os.path.exists(csv_path):
            csv_path = find_file(csv_path)
    print('Cargando test desde', csv_path)
    df = pd.read_csv(csv_path)
    X = df.values.astype(np.float32)
    X = X.reshape(-1, 1, IMG_ROWS, IMG_COLS) / 255.0
    return X


def train_and_eval(quick_debug=False):
    nrows = 1000 if quick_debug else None
    X, y = load_train(nrows=nrows)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42, stratify=np.argmax(y, axis=1))
    model = SimpleCNN()
    trainer = Trainer(model, lr=0.01, batch_size=64 if not quick_debug else 16)
    epochs = 3 if quick_debug else 12
    print(f"Entrenando: X_train={X_train.shape}, X_val={X_val.shape}, epochs={epochs}")
    for e in range(1, epochs+1):
        loss = trainer.train_epoch(X_train, y_train)
        val_loss, val_acc = trainer.evaluate(X_val, y_val)
        print(f"Epoch {e}/{epochs} - loss={loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
        model.save_weights(WEIGHTS_PATH)
    print('Entrenamiento completado. Pesos guardados en', WEIGHTS_PATH)
    return model


def predict_test(model):
    try:
        X_test = load_test()
    except FileNotFoundError as e:
        print(e)
        return

        print('No se encontró', TEST_CSV)
        return
    X_test = load_test(TEST_CSV)
    preds, _ = model.predict(X_test)
    image_ids = np.arange(1, len(preds)+1)
    sub = pd.DataFrame({'ImageId': image_ids, 'Label': preds})
    sub.to_csv(SUBMISSION_CSV, index=False)
    print('Predicciones guardadas en', SUBMISSION_CSV)


# ============================================================================
# FUNCIONES AUXILIARES / DEMOS (mantengo tus demos, adaptadas a logits)
# ============================================================================

def visualize_convolution():
    image = np.array([
        [1,2,3,4,5],
        [2,3,4,5,6],
        [3,4,5,6,7],
        [4,5,6,7,8],
        [5,6,7,8,9]
    ], dtype=float)
    kernel = np.array([[-1,0,1],[-1,0,1],[-1,0,1]], dtype=float)
    print('\n=== Ejemplo de Convolución Manual ===')
    print('\nImagen de entrada (5x5):')
    print(image)
    print('\nKernel (3x3):')
    print(kernel)
    output = np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            region = image[i:i+3,j:j+3]
            output[i,j] = np.sum(region * kernel)
    print('\nResultado de la convolución (3x3):')
    print(output)
    output_relu = Activation.relu(output)
    print('\nDespués de ReLU:')
    print(output_relu)


def demonstrate_activations():
    x = np.linspace(-3,3,100)
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.plot(x, Activation.relu(x), 'b-')
    plt.title('ReLU')
    plt.subplot(1,3,2)
    plt.plot(x, Activation.sigmoid(x), 'r-')
    plt.title('Sigmoid')
    plt.subplot(1,3,3)
    plt.plot(x, Activation.tanh(x), 'g-')
    plt.title('Tanh')
    plt.tight_layout()
    plt.savefig('activation_functions.png', dpi=150, bbox_inches='tight')
    print("Gráfica de funciones de activación guardada como 'activation_functions.png'")


def test_network():
    print('\n' + '='*60)
    print('PRUEBA DE RED NEURONAL CONVOLUCIONAL')
    print('='*60)
    image = np.random.randint(0,256,(28,28)).astype(float)
    image = (image - 127.5) / 127.5
    image = image.reshape(1,1,28,28)
    print(f'Imagen de entrada creada: forma {image.shape}')
    cnn = SimpleCNN()
    cnn.print_architecture = lambda: print('\nArquitectura: ' + ', '.join([repr(l) for l in cnn.layers]))
    cnn.print_architecture()
    print('Ejecutando forward pass...')
    logits = cnn.forward(image)
    probs = Activation.softmax(logits)
    print('\n=== Resultados de la Predicción ===')
    for i in range(10):
        print(f'Clase {i}: {probs[0,i]:.6f}')
    print(f'\nSuma de probabilidades: {np.sum(probs[0]):.6f}')
    predicted_class = np.argmax(probs, axis=1)[0]
    print(f'\nClase predicha: {predicted_class}')
    true_label = np.zeros((1,10))
    true_label[0,3] = 1
    loss, _ = softmax_cross_entropy_with_logits(logits, true_label)
    print(f'\nCross-Entropy Loss (etiqueta 3): {loss:.6f}')


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print('='*60)
    print('CNN NumPy - Entrenamiento con CSV (train.csv/test.csv)')
    print('='*60)

    # Demo rápido
    try:
        visualize_convolution()
        demonstrate_pooling = lambda: None
    except Exception:
        pass

    # Cambiar a True para debug rápido (usa subset para test)
    quick_debug = True

    # Entrenamiento + predicción
    model = train_and_eval(quick_debug=quick_debug)
    predict_test(model)
