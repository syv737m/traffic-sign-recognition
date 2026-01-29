import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import os
import cv2

# --- KONFIGURACJA ---
# Upewnij się, że ta nazwa folderu zgadza się z tym, co utworzysz w Kroku 4
DATA_PATH = 'gtsrb-small'
NUM_CLASSES = 43
IMG_SIZE = 30


def load_data(path):
    images = []
    labels = []
    # Szukamy folderu Train wewnątrz folderu gtsrb-small
    train_path = os.path.join(path, 'Train')

    print(f"Szukam danych w: {train_path}")
    if not os.path.exists(train_path):
        print(f"BŁĄD: Nie znaleziono folderu: {train_path}")
        print("Upewnij się, że utworzyłeś folder 'gtsrb-small' i wrzuciłeś tam folder 'Train'.")
        return np.array([]), np.array([])

    for i in range(NUM_CLASSES):
        path_class = os.path.join(train_path, str(i))
        if not os.path.isdir(path_class):
            continue

        images_list = os.listdir(path_class)
        # Wczytujemy max 100 zdjęć z każdej klasy dla szybkiego testu
        # Usuń [:100] w nawiasie kwadratowym, aby trenować na wszystkim
        for img_name in images_list[:100]:
            try:
                img_path = os.path.join(path_class, img_name)
                image = cv2.imread(img_path)
                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                images.append(image)
                labels.append(i)
            except:
                pass
    print(f"Sukces! Wczytano {len(images)} zdjęć.")
    return np.array(images), np.array(labels)


# --- START ---
X, y = load_data(DATA_PATH)

if len(X) > 0:
    # Normalizacja
    X = X.astype('float32') / 255.0
    y = to_categorical(y, NUM_CLASSES)

    # Podział danych
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.176, random_state=42)

    # Model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Trening
    print("Rozpoczynam trenowanie...")
    history = model.fit(X_train, y_train, batch_size=32, epochs=5, validation_data=(X_val, y_val))

    # Wynik
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Dokładność na zbiorze testowym: {test_acc:.4f}")

    model.save('traffic_sign_model.h5')
else:
    print("Program zatrzymany - brak danych.")