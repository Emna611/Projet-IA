"""
CNN pour la détection de maladies des feuilles de tomate
Dataset: PlantVillage - Tomato classes
Classification binaire: Saine (healthy) vs Malade (diseased)

Auteur: GitHub Copilot
Date: 2026
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import shutil

# ============================================
# Configuration
# ============================================
BALANCE_DATASET = True  # Activer l'équilibrage des classes
USE_CLASS_WEIGHTS = True  # Utiliser les poids de classe pendant l'entraînement
IMG_HEIGHT = 96  # Taille optimisée pour ESP32-CAM
IMG_WIDTH = 96
BATCH_SIZE = 16  # Batch plus petit pour meilleure généralisation
EPOCHS = 100
LEARNING_RATE = 0.0005  # Learning rate plus faible

# Chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)  # PlantVillage-Dataset
DATASET_DIR = os.path.join(PARENT_DIR, "raw", "color")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "processed_data")

# Classes de tomates dans le dataset
TOMATO_CLASSES = {
    'healthy': ['Tomato___healthy'],
    'diseased': [
        'Tomato___Bacterial_spot',
        'Tomato___Early_blight',
        'Tomato___Late_blight',
        'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot',
        'Tomato___Tomato_mosaic_virus',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
    ]
}


def remove_readonly(func, path, excinfo):
    """Gère les fichiers en lecture seule sur Windows"""
    import stat
    os.chmod(path, stat.S_IWRITE)
    func(path)


def prepare_binary_dataset():
    """Prépare le dataset pour classification binaire (saine vs malade) avec équilibrage"""
    print("Préparation du dataset binaire...")
    
    # Créer les dossiers de sortie
    train_dir = os.path.join(PROCESSED_DATA_DIR, 'train')
    val_dir = os.path.join(PROCESSED_DATA_DIR, 'validation')
    
    # Supprimer les anciens dossiers pour recréer avec équilibrage
    if os.path.exists(PROCESSED_DATA_DIR):
        try:
            shutil.rmtree(PROCESSED_DATA_DIR, onerror=remove_readonly)
        except Exception as e:
            print(f"  Avertissement: Impossible de supprimer {PROCESSED_DATA_DIR}: {e}")
            print("  Nettoyage manuel des dossiers...")
    
    for split_dir in [train_dir, val_dir]:
        for category in ['healthy', 'diseased']:
            os.makedirs(os.path.join(split_dir, category), exist_ok=True)
    
    # Collecter toutes les images par catégorie
    all_data = {}
    for category, class_names in TOMATO_CLASSES.items():
        all_images = []
        
        for class_name in class_names:
            class_path = os.path.join(DATASET_DIR, class_name)
            if os.path.exists(class_path):
                images = [os.path.join(class_path, img) for img in os.listdir(class_path) 
                         if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
                all_images.extend(images)
        
        np.random.shuffle(all_images)
        all_data[category] = all_images
    
    # Équilibrage des classes par sous-échantillonnage
    if BALANCE_DATASET:
        min_samples = min(len(all_data['healthy']), len(all_data['diseased']))
        print(f"\n  Équilibrage activé!")
        print(f"  Avant: healthy={len(all_data['healthy'])}, diseased={len(all_data['diseased'])}")
        
        # Sous-échantillonner la classe majoritaire
        for category in all_data:
            if len(all_data[category]) > min_samples:
                all_data[category] = all_data[category][:min_samples]
        
        print(f"  Après: healthy={len(all_data['healthy'])}, diseased={len(all_data['diseased'])}")
    
    # Diviser et copier les images
    for category, all_images in all_data.items():
        # Diviser 80/20
        split_idx = int(len(all_images) * 0.8)
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]
        
        print(f"  {category}: {len(train_images)} train, {len(val_images)} validation")
        
        # Copier vers les dossiers
        for i, img_path in enumerate(train_images):
            dst = os.path.join(train_dir, category, f"{category}_{i}.jpg")
            shutil.copy2(img_path, dst)
        
        for i, img_path in enumerate(val_images):
            dst = os.path.join(val_dir, category, f"{category}_{i}.jpg")
            shutil.copy2(img_path, dst)
    
    return train_dir, val_dir


def create_cnn_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    """
    Crée un modèle CNN avec forte régularisation pour éviter l'overfitting
    Architecture plus simple et plus robuste
    """
    from tensorflow.keras import regularizers
    
    model = keras.Sequential([
        # Couche d'entrée avec normalisation
        layers.Input(shape=input_shape),
        layers.Rescaling(1./255),
        
        # Bloc 1 - Extraction de features de bas niveau
        layers.Conv2D(16, (3, 3), padding='same', kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Bloc 2
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Bloc 3
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Classification
        layers.GlobalAveragePooling2D(),
        layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # Sortie binaire
    ])
    
    return model


def create_data_generators(train_dir, val_dir):
    """Crée les générateurs de données avec forte augmentation pour éviter l'overfitting"""
    
    # Augmentation FORTE pour l'entraînement - réduit l'overfitting
    train_datagen = ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.3,
        shear_range=0.2,
        brightness_range=[0.6, 1.4],
        channel_shift_range=30,
        fill_mode='nearest'
    )
    
    # Pas d'augmentation pour la validation
    val_datagen = ImageDataGenerator()
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, val_generator


def compute_weights(train_gen):
    """Calcule les poids de classe pour gérer le déséquilibre"""
    if not USE_CLASS_WEIGHTS:
        return None
    
    # Obtenir les labels
    labels = train_gen.classes
    
    # Calculer les poids
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    class_weight_dict = dict(enumerate(class_weights))
    print(f"  Poids des classes: {class_weight_dict}")
    
    return class_weight_dict


def train_model(model, train_gen, val_gen):
    """Entraîne le modèle avec callbacks et équilibrage des classes"""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Calculer les poids de classe
    class_weights = compute_weights(train_gen)
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(OUTPUT_DIR, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Compilation
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(name='precision'), 
                 keras.metrics.Recall(name='recall')]
    )
    
    # Entraînement avec poids de classe
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    return history


def plot_training_history(history):
    """Affiche les courbes d'entraînement"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'), dpi=150)
    plt.close()  # Fermer la figure au lieu de bloquer avec show()
    print("Graphiques d'historique sauvegardés!")


def convert_to_tflite(model_path, output_path):
    """Convertit le modèle en TensorFlow Lite pour ESP32"""
    print("\nConversion en TensorFlow Lite...")
    
    # Charger le modèle
    model = keras.models.load_model(model_path)
    
    # Convertir en TFLite avec quantification INT8
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.int8]
    
    # Quantification représentative
    def representative_dataset():
        for _ in range(100):
            data = np.random.rand(1, IMG_HEIGHT, IMG_WIDTH, 3).astype(np.float32)
            yield [data]
    
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    
    tflite_model = converter.convert()
    
    # Sauvegarder
    tflite_path = os.path.join(output_path, 'tomato_disease_model.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"Modèle TFLite sauvegardé: {tflite_path}")
    print(f"Taille du modèle: {len(tflite_model) / 1024:.2f} KB")
    
    # Générer le fichier header C pour ESP32
    generate_c_array(tflite_model, output_path)
    
    return tflite_path


def generate_c_array(model_data, output_path):
    """Génère un fichier .h avec le modèle en tableau C"""
    header_path = os.path.join(output_path, 'tomato_model_data.h')
    
    with open(header_path, 'w') as f:
        f.write("// Modèle TFLite pour détection de maladies des feuilles de tomate\n")
        f.write("// Généré automatiquement - Ne pas modifier\n\n")
        f.write("#ifndef TOMATO_MODEL_DATA_H\n")
        f.write("#define TOMATO_MODEL_DATA_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"const unsigned int tomato_model_data_len = {len(model_data)};\n")
        f.write("alignas(8) const unsigned char tomato_model_data[] = {\n  ")
        
        for i, byte in enumerate(model_data):
            if i > 0:
                f.write(",")
                if i % 12 == 0:
                    f.write("\n  ")
                else:
                    f.write(" ")
            f.write(f"0x{byte:02x}")
        
        f.write("\n};\n\n")
        f.write("#endif // TOMATO_MODEL_DATA_H\n")
    
    print(f"Header C généré: {header_path}")


def evaluate_model(model, val_gen):
    """Évalue le modèle et affiche les métriques"""
    print("\n" + "="*50)
    print("ÉVALUATION DU MODÈLE")
    print("="*50)
    
    # Prédictions
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = val_gen.classes
    
    # Rapport de classification
    print("\nRapport de classification:")
    print(classification_report(y_true, y_pred, target_names=['diseased', 'healthy']))
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    print("\nMatrice de confusion:")
    print(cm)
    
    # Sauvegarder la matrice de confusion
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de Confusion')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Malade', 'Saine'])
    plt.yticks(tick_marks, ['Malade', 'Saine'])
    plt.xlabel('Prédiction')
    plt.ylabel('Réalité')
    
    # Ajouter les valeurs dans les cellules
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()  # Fermer la figure au lieu de bloquer avec show()
    print("Matrice de confusion sauvegardée!")


def main():
    """Fonction principale"""
    print("="*60)
    print("CNN - Détection de Maladies des Feuilles de Tomate")
    print("="*60)
    
    # Vérifier si le dataset existe
    if not os.path.exists(DATASET_DIR):
        print(f"ERREUR: Dataset non trouvé dans {DATASET_DIR}")
        return
    
    # Préparer le dataset
    print("\n1. Préparation du dataset...")
    train_dir, val_dir = prepare_binary_dataset()
    
    # Créer les générateurs
    print("\n2. Création des générateurs de données...")
    train_gen, val_gen = create_data_generators(train_dir, val_dir)
    print(f"   Classes: {train_gen.class_indices}")
    
    # Créer le modèle
    print("\n3. Création du modèle CNN...")
    model = create_cnn_model()
    model.summary()
    
    # Entraîner le modèle
    print("\n4. Entraînement du modèle...")
    history = train_model(model, train_gen, val_gen)
    
    # Afficher l'historique
    print("\n5. Visualisation des résultats...")
    plot_training_history(history)
    
    # Évaluer le modèle
    print("\n6. Évaluation du modèle...")
    evaluate_model(model, val_gen)
    
    # Convertir en TFLite
    print("\n7. Conversion pour ESP32-CAM...")
    model_path = os.path.join(OUTPUT_DIR, 'best_model.keras')
    convert_to_tflite(model_path, OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("TERMINÉ!")
    print(f"Les fichiers sont dans: {OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
