# 🍅 Détecteur de Maladies des Feuilles de Tomate

Ce projet utilise un réseau de neurones convolutionnel (CNN) pour détecter si une feuille de tomate est **saine** ou **malade**, avec déploiement sur **ESP32-CAM**.

## 📁 Structure du Projet

```
tomato_cnn/
├── train_tomato_cnn.py      # Script d'entraînement du modèle CNN
├── esp32cam_tomato_detector.ino  # Code Arduino pour ESP32-CAM
├── requirements.txt          # Dépendances Python
├── README.md                 # Ce fichier
├── output/                   # Dossier de sortie (généré)
│   ├── best_model.keras     # Modèle entraîné
│   ├── tomato_disease_model.tflite  # Modèle TFLite
│   ├── tomato_model_data.h  # Header C pour ESP32
│   ├── training_history.png # Courbes d'entraînement
│   └── confusion_matrix.png # Matrice de confusion
└── processed_data/           # Dataset préparé (généré)
    ├── train/
    │   ├── healthy/
    │   └── diseased/
    └── validation/
        ├── healthy/
        └── diseased/
```

## 🔬 Classes du Dataset

Le modèle effectue une **classification binaire** :

### ✅ Saine (Healthy)
- `Tomato___healthy`

### ❌ Malade (Diseased)
- `Tomato___Bacterial_spot`
- `Tomato___Early_blight`
- `Tomato___Late_blight`
- `Tomato___Leaf_Mold`
- `Tomato___Septoria_leaf_spot`
- `Tomato___Spider_mites Two-spotted_spider_mite`
- `Tomato___Target_Spot`
- `Tomato___Tomato_mosaic_virus`
- `Tomato___Tomato_Yellow_Leaf_Curl_Virus`

## 🚀 Guide d'Utilisation

### 1. Entraîner le Modèle (Python)

```bash
# Installer les dépendances
pip install -r requirements.txt

# Lancer l'entraînement
python train_tomato_cnn.py
```

Le script va :
1. Préparer le dataset (healthy vs diseased)
2. Créer et entraîner le modèle CNN
3. Sauvegarder le meilleur modèle
4. Convertir en TensorFlow Lite
5. Générer le fichier header C pour ESP32

### 2. Déployer sur ESP32-CAM (Arduino)

#### Prérequis
- Arduino IDE ou PlatformIO
- ESP32 Board Support
- TensorFlow Lite for Microcontrollers

#### Installation

1. **Installer les bibliothèques Arduino :**
   - ESP32 Board (via Boards Manager)
   - `TensorFlowLite_ESP32` (via Library Manager)

2. **Copier les fichiers :**
   - Copier `tomato_model_data.h` (généré par Python) dans le dossier du projet Arduino
   - Ouvrir `esp32cam_tomato_detector.ino`

3. **Configuration ESP32-CAM :**
   ```
   Board: AI Thinker ESP32-CAM
   Upload Speed: 115200
   Flash Frequency: 80MHz
   Flash Mode: QIO
   Partition Scheme: Huge APP (3MB No OTA)
   ```

4. **Téléverser le code**

### 3. Utilisation

Une fois téléversé, ouvrir le moniteur série (115200 baud) :

| Commande | Description |
|----------|-------------|
| `c` | Capturer et analyser une image |
| `a` | Activer/désactiver le mode automatique |
| `s` | Afficher les statistiques système |
| `h` | Afficher l'aide |

## 🏗️ Architecture du Modèle

```
Input (96x96x3)
    ↓
Conv2D(32) → BatchNorm → ReLU → MaxPool → Dropout
    ↓
Conv2D(64) → BatchNorm → ReLU → MaxPool → Dropout
    ↓
Conv2D(128) → BatchNorm → ReLU → MaxPool → Dropout
    ↓
Conv2D(128) → BatchNorm → ReLU → MaxPool → Dropout
    ↓
GlobalAveragePooling2D
    ↓
Dense(64) → ReLU → Dropout
    ↓
Dense(1) → Sigmoid
    ↓
Output (0 = Malade, 1 = Saine)
```

## ⚙️ Paramètres

### Entraînement
| Paramètre | Valeur |
|-----------|--------|
| Taille image | 96×96 |
| Batch size | 32 |
| Epochs max | 50 |
| Learning rate | 0.001 |
| Optimiseur | Adam |
| Loss | Binary Crossentropy |

### ESP32-CAM
| Paramètre | Valeur |
|-----------|--------|
| Résolution | 96×96 |
| Arena TFLite | 150 KB |
| Seuil confiance | 70% |
| Intervalle auto | 5 sec |

## 📊 Métriques Attendues

Après entraînement complet :
- **Accuracy** : ~92-95%
- **Precision** : ~90-94%
- **Recall** : ~91-95%
- **F1-Score** : ~91-94%

## 🔧 Personnalisation

### Augmenter la précision
- Augmenter les epochs
- Ajouter plus de couches
- Utiliser transfer learning (MobileNet)

### Réduire la taille du modèle
- Réduire les filtres Conv2D
- Utiliser une quantification plus agressive
- Réduire la taille d'entrée (64×64)

### Multi-classes
Pour classifier les maladies spécifiques, modifier :
```python
# Dans train_tomato_cnn.py
layers.Dense(10, activation='softmax')  # 10 classes
loss='categorical_crossentropy'
```

## ⚠️ Limitations

1. **Éclairage** : Les performances dépendent de l'éclairage lors de la capture
2. **Position** : La feuille doit être bien centrée dans l'image
3. **Arrière-plan** : Un fond uniforme améliore les résultats
4. **Mémoire** : L'ESP32 a une RAM limitée (~520 KB)

## 📝 Licence

Ce projet est fourni à titre éducatif. Le dataset PlantVillage est publiquement disponible pour la recherche.

## 🤝 Contributions

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou une pull request.
