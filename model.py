import tensorflow as tf
from tensorflow import keras

SIMBOLS = ["circulo", "triangulo", "espiral", "cruz", "estrela"]
NUM_CLASSES = len(SIMBOLS)

def create_model():
    # Criando o modelo em camadas
    model = keras.Sequential([
        # Define o formato da entrada (64x64 em escala de cinza)
        keras.layers.Input(shape=(64, 64, 1)),
        
        # Cria as camadas do modelo
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        # Diminui a imagem pela metade
        keras.layers.MaxPooling2D(),
        
        # 64 filtros para padrões mais complexos
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(),

        # Transforma os dados em uma lista de números
        keras.layers.Flatten(),
        
        # Lê os valores do Flatten e faz a decisão da resposta
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.4),
        
        # 5 neurônios, cada um com uma chance de acertar o simbolo, somando 100%
        keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])
        
    model.compile(
        optimizer="adam",   # ajusta os pesos de cada erro
        loss="sparse_categorical_crossentropy", # mede o tamanho do erro
        metrics=["accuracy"]    # exibe o percentual de acerto durante o treino
    )
    
    return model

if __name__ == "__main__":
    model = create_model()
    model.summary()
    