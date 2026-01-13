#!/usr/bin/env python3
"""
Script de finalisation : évaluation, conversion TFLite et génération du header C
Exécuter après l'entraînement si le script principal est bloqué
"""

import os
import sys
import numpy as np

# Configuration des chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")

# Configuration de matplotlib pour mode non-interactif
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Importer TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras

# Configuration
IMG_SIZE = 96
CLASS_NAMES = ['diseased', 'healthy']  # 0 = diseased, 1 = healthy

def load_model():
    """Charge le modèle entraîné"""
    model_path = os.path.join(OUTPUT_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        print(f"Erreur: Modèle non trouvé: {model_path}")
        sys.exit(1)
    
    print(f"Chargement du modèle: {model_path}")
    model = keras.models.load_model(model_path)
    return model

def load_validation_data():
    """Charge les données de validation"""
    val_dir = os.path.join(PROCESSED_DIR, "val")
    if not os.path.exists(val_dir):
        print(f"Erreur: Données de validation non trouvées: {val_dir}")
        return None, None
    
    print("Chargement des données de validation...")
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels='inferred',
        label_mode='int',
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        shuffle=False
    )
    
    # Normaliser les images
    normalization_layer = keras.layers.Rescaling(1./255)
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    
    return val_ds

def evaluate_model(model, val_ds):
    """Évalue le modèle sur les données de validation"""
    print("\n" + "="*60)
    print("6. Évaluation du modèle")
    print("="*60)
    
    # Évaluation
    results = model.evaluate(val_ds, verbose=1)
    print(f"\nRésultats sur validation:")
    print(f"  - Loss: {results[0]:.4f}")
    print(f"  - Accuracy: {results[1]*100:.2f}%")
    if len(results) > 2:
        print(f"  - Precision: {results[2]*100:.2f}%")
    if len(results) > 3:
        print(f"  - Recall: {results[3]*100:.2f}%")
    
    # Prédictions pour matrice de confusion
    print("\nGénération de la matrice de confusion...")
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        predictions = model.predict(images, verbose=0)
        predicted_classes = (predictions > 0.5).astype(int).flatten()
        y_pred.extend(predicted_classes)
        y_true.extend(labels.numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calcul matrice de confusion
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(y_true, y_pred)
    
    # Visualisation
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           title='Matrice de Confusion',
           ylabel='Vraie classe',
           xlabel='Classe prédite')
    
    # Ajouter les valeurs dans les cellules
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Matrice de confusion sauvegardée: {cm_path}")
    
    # Rapport de classification
    print("\nRapport de classification:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    return results

def convert_to_tflite(model):
    """Convertit le modèle en TensorFlow Lite"""
    print("\n" + "="*60)
    print("7. Conversion en TensorFlow Lite")
    print("="*60)
    
    # Convertir
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimisations pour ESP32
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float32]  # Garder float32 pour compatibilité
    
    print("Conversion en cours...")
    tflite_model = converter.convert()
    
    # Sauvegarder
    tflite_path = os.path.join(OUTPUT_DIR, "tomato_disease_model.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"Modèle TFLite sauvegardé: {tflite_path}")
    print(f"Taille du modèle: {size_kb:.2f} KB")
    
    return tflite_model, tflite_path

def generate_c_array(tflite_model):
    """Génère le fichier header C pour ESP32"""
    print("\n" + "="*60)
    print("8. Génération du fichier C header")
    print("="*60)
    
    c_header_path = os.path.join(OUTPUT_DIR, "tomato_model_data.h")
    
    # Convertir en array hexadécimal
    hex_array = ', '.join([f'0x{b:02x}' for b in tflite_model])
    
    c_content = f'''// Fichier généré automatiquement - Ne pas modifier
// Modèle CNN pour détection de maladies des feuilles de tomate
// Pour ESP32-CAM

#ifndef TOMATO_MODEL_DATA_H
#define TOMATO_MODEL_DATA_H

// Taille du modèle en bytes
const unsigned int tomato_model_data_len = {len(tflite_model)};

// Données du modèle TensorFlow Lite
alignas(8) const unsigned char tomato_model_data[] = {{
    {hex_array}
}};

// Configuration du modèle
#define MODEL_INPUT_WIDTH  96
#define MODEL_INPUT_HEIGHT 96
#define MODEL_INPUT_CHANNELS 3
#define MODEL_CLASSES 2

// Labels des classes
const char* CLASS_LABELS[] = {{"Malade", "Sain"}};

// Seuil de confiance pour la classification
#define CONFIDENCE_THRESHOLD 0.5f

#endif // TOMATO_MODEL_DATA_H
'''
    
    with open(c_header_path, 'w') as f:
        f.write(c_content)
    
    print(f"Header C généré: {c_header_path}")
    print(f"Taille du tableau: {len(tflite_model)} bytes")
    
    return c_header_path

def main():
    print("="*60)
    print("FINALISATION DE L'ENTRAÎNEMENT CNN")
    print("Détection Maladies Feuilles de Tomate")
    print("="*60)
    
    # 1. Charger le modèle
    model = load_model()
    model.summary()
    
    # 2. Charger les données de validation
    val_ds = load_validation_data()
    
    # 3. Évaluer si données disponibles
    if val_ds is not None:
        evaluate_model(model, val_ds)
    else:
        print("Données de validation non disponibles, évaluation ignorée")
    
    # 4. Convertir en TFLite
    tflite_model, tflite_path = convert_to_tflite(model)
    
    # 5. Générer header C
    c_header_path = generate_c_array(tflite_model)
    
    # Résumé final
    print("\n" + "="*60)
    print("TERMINÉ AVEC SUCCÈS!")
    print("="*60)
    print(f"\nFichiers générés:")
    print(f"  1. Modèle Keras: {os.path.join(OUTPUT_DIR, 'best_model.keras')}")
    print(f"  2. Historique: {os.path.join(OUTPUT_DIR, 'training_history.png')}")
    print(f"  3. Matrice confusion: {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")
    print(f"  4. Modèle TFLite: {tflite_path}")
    print(f"  5. Header C: {c_header_path}")
    
    print("\n" + "="*60)
    print("PROCHAINES ÉTAPES POUR ESP32-CAM:")
    print("="*60)
    print("1. Copier 'tomato_model_data.h' dans votre projet Arduino")
    print("2. Ouvrir 'esp32cam_tomato_detector.ino' dans Arduino IDE")
    print("3. Installer les bibliothèques requises (TensorFlowLite_ESP32)")
    print("4. Sélectionner la carte: AI Thinker ESP32-CAM")
    print("5. Téléverser le code sur l'ESP32-CAM")

if __name__ == "__main__":
    main()
