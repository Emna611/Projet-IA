/**
 * ESP32-CAM - Détecteur de Maladies des Feuilles de Tomate
 * 
 * Ce code utilise TensorFlow Lite Micro pour exécuter un modèle CNN
 * sur l'ESP32-CAM afin de détecter si une feuille de tomate est saine ou malade.
 * 
 * Matériel requis:
 * - ESP32-CAM (AI Thinker)
 * - Alimentation 5V
 * - Câble USB-TTL pour programmation
 * 
 * Bibliothèques requises:
 * - ESP32 Arduino Core
 * - TensorFlow Lite Micro
 * 
 * Auteur: GitHub Copilot
 * Date: 2026
 */

#include <Arduino.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Inclure le modèle (généré par le script Python)
#include "tomato_model_data.h"

// ============================================
// Configuration de la caméra ESP32-CAM AI Thinker
// ============================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// LED Flash
#define LED_GPIO_NUM       4

// ============================================
// Configuration du modèle
// ============================================
#define IMG_WIDTH         96
#define IMG_HEIGHT        96
#define IMG_CHANNELS      3
#define TENSOR_ARENA_SIZE 150 * 1024  // 150 KB pour l'arène de tenseurs

// Seuil de confiance pour la classification
#define CONFIDENCE_THRESHOLD 0.7

// ============================================
// Variables globales TensorFlow Lite
// ============================================
namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;
  
  // Arène de mémoire pour TensorFlow Lite
  alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];
}

// ============================================
// Variables globales de l'application
// ============================================
bool cameraInitialized = false;
bool modelInitialized = false;

// Résultat de la classification
enum LeafStatus {
  UNKNOWN = 0,
  HEALTHY = 1,
  DISEASED = 2
};

struct ClassificationResult {
  LeafStatus status;
  float confidence;
  unsigned long timestamp;
};

ClassificationResult lastResult = {UNKNOWN, 0.0, 0};

// ============================================
// Initialisation de la caméra
// ============================================
bool initCamera() {
  Serial.println("Initialisation de la caméra...");
  
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;  // Format RGB pour le traitement
  
  // Configuration pour la mémoire limitée de l'ESP32
  config.frame_size = FRAMESIZE_96X96;  // 96x96 pour correspondre au modèle
  config.jpeg_quality = 12;
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  
  // Initialiser la caméra
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Erreur initialisation caméra: 0x%x\n", err);
    return false;
  }
  
  // Ajuster les paramètres du capteur
  sensor_t* s = esp_camera_sensor_get();
  if (s != NULL) {
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 0);
    s->set_gain_ctrl(s, 1);
    s->set_agc_gain(s, 0);
    s->set_gainceiling(s, (gainceiling_t)0);
    s->set_bpc(s, 0);
    s->set_wpc(s, 1);
    s->set_raw_gma(s, 1);
    s->set_lenc(s, 1);
    s->set_hmirror(s, 0);
    s->set_vflip(s, 0);
  }
  
  Serial.println("Caméra initialisée avec succès!");
  return true;
}

// ============================================
// Initialisation du modèle TensorFlow Lite
// ============================================
bool initModel() {
  Serial.println("Initialisation du modèle TensorFlow Lite...");
  
  // Créer le reporter d'erreurs
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;
  
  // Charger le modèle
  model = tflite::GetModel(tomato_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("Erreur: Version du modèle (%d) != Version du schéma (%d)\n",
                  model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }
  
  // Créer le résolveur d'opérations
  static tflite::AllOpsResolver resolver;
  
  // Créer l'interpréteur
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, TENSOR_ARENA_SIZE, error_reporter);
  interpreter = &static_interpreter;
  
  // Allouer la mémoire pour les tenseurs
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("Erreur: Impossible d'allouer les tenseurs!");
    return false;
  }
  
  // Obtenir les pointeurs vers les tenseurs d'entrée/sortie
  input = interpreter->input(0);
  output = interpreter->output(0);
  
  // Afficher les informations sur les tenseurs
  Serial.printf("Tenseur d'entrée: %dx%dx%d, type: %d\n",
                input->dims->data[1], input->dims->data[2], 
                input->dims->data[3], input->type);
  Serial.printf("Tenseur de sortie: %d éléments, type: %d\n",
                output->dims->data[1], output->type);
  
  Serial.println("Modèle initialisé avec succès!");
  return true;
}

// ============================================
// Conversion RGB565 vers RGB888
// ============================================
void rgb565ToRgb888(uint16_t rgb565, uint8_t* r, uint8_t* g, uint8_t* b) {
  *r = ((rgb565 >> 11) & 0x1F) << 3;
  *g = ((rgb565 >> 5) & 0x3F) << 2;
  *b = (rgb565 & 0x1F) << 3;
}

// ============================================
// Prétraitement de l'image pour le modèle
// ============================================
bool preprocessImage(camera_fb_t* fb) {
  if (fb == NULL || fb->buf == NULL) {
    Serial.println("Erreur: Frame buffer invalide!");
    return false;
  }
  
  // Vérifier les dimensions
  if (fb->width != IMG_WIDTH || fb->height != IMG_HEIGHT) {
    Serial.printf("Erreur: Dimensions incorrectes (%dx%d vs %dx%d)\n",
                  fb->width, fb->height, IMG_WIDTH, IMG_HEIGHT);
    return false;
  }
  
  // Convertir l'image RGB565 en entrée du modèle (uint8 ou int8 selon quantification)
  uint16_t* pixels = (uint16_t*)fb->buf;
  uint8_t* input_data = input->data.uint8;
  
  for (int y = 0; y < IMG_HEIGHT; y++) {
    for (int x = 0; x < IMG_WIDTH; x++) {
      int idx = y * IMG_WIDTH + x;
      uint16_t pixel = pixels[idx];
      
      uint8_t r, g, b;
      rgb565ToRgb888(pixel, &r, &g, &b);
      
      // Remplir le tenseur d'entrée (format HWC)
      int tensor_idx = (y * IMG_WIDTH + x) * IMG_CHANNELS;
      input_data[tensor_idx + 0] = r;
      input_data[tensor_idx + 1] = g;
      input_data[tensor_idx + 2] = b;
    }
  }
  
  return true;
}

// ============================================
// Exécuter l'inférence
// ============================================
ClassificationResult runInference() {
  ClassificationResult result = {UNKNOWN, 0.0, millis()};
  
  // Exécuter l'inférence
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial.println("Erreur: Échec de l'inférence!");
    return result;
  }
  
  // Lire la sortie (valeur entre 0 et 255 pour uint8, ou 0-1 pour float)
  float prediction;
  
  if (output->type == kTfLiteUInt8) {
    // Dé-quantifier la sortie
    float scale = output->params.scale;
    int32_t zero_point = output->params.zero_point;
    prediction = (output->data.uint8[0] - zero_point) * scale;
  } else {
    prediction = output->data.f[0];
  }
  
  // Interpréter le résultat
  // 0 = diseased, 1 = healthy (selon l'ordre alphabétique des dossiers)
  result.confidence = prediction > 0.5 ? prediction : 1.0 - prediction;
  result.status = prediction > 0.5 ? HEALTHY : DISEASED;
  
  return result;
}

// ============================================
// Capturer et classifier une image
// ============================================
ClassificationResult captureAndClassify() {
  ClassificationResult result = {UNKNOWN, 0.0, millis()};
  
  // Allumer la LED flash
  digitalWrite(LED_GPIO_NUM, HIGH);
  delay(100);
  
  // Capturer l'image
  camera_fb_t* fb = esp_camera_fb_get();
  
  // Éteindre la LED
  digitalWrite(LED_GPIO_NUM, LOW);
  
  if (fb == NULL) {
    Serial.println("Erreur: Impossible de capturer l'image!");
    return result;
  }
  
  // Prétraiter l'image
  if (!preprocessImage(fb)) {
    esp_camera_fb_return(fb);
    return result;
  }
  
  // Libérer le frame buffer avant l'inférence (économiser la RAM)
  esp_camera_fb_return(fb);
  
  // Exécuter l'inférence
  unsigned long startTime = millis();
  result = runInference();
  unsigned long inferenceTime = millis() - startTime;
  
  Serial.printf("Temps d'inférence: %lu ms\n", inferenceTime);
  
  return result;
}

// ============================================
// Afficher le résultat
// ============================================
void displayResult(ClassificationResult result) {
  Serial.println("\n========================================");
  Serial.println("       RÉSULTAT DE L'ANALYSE");
  Serial.println("========================================");
  
  if (result.status == UNKNOWN) {
    Serial.println("État: INCONNU");
    Serial.println("Erreur lors de l'analyse.");
  } else if (result.status == HEALTHY) {
    Serial.println("État: FEUILLE SAINE ✓");
    Serial.printf("Confiance: %.1f%%\n", result.confidence * 100);
    Serial.println("La feuille de tomate semble en bonne santé.");
  } else {
    Serial.println("État: FEUILLE MALADE ✗");
    Serial.printf("Confiance: %.1f%%\n", result.confidence * 100);
    Serial.println("ATTENTION: Maladie détectée!");
    Serial.println("Recommandation: Vérifier la plante et");
    Serial.println("consulter un expert agricole.");
  }
  
  // Avertissement si confiance faible
  if (result.confidence < CONFIDENCE_THRESHOLD && result.status != UNKNOWN) {
    Serial.println("\n⚠️ ATTENTION: Confiance faible!");
    Serial.println("Résultat à vérifier manuellement.");
  }
  
  Serial.println("========================================\n");
}

// ============================================
// Setup
// ============================================
void setup() {
  // Initialiser la communication série
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  delay(1000);
  
  Serial.println("\n");
  Serial.println("╔═══════════════════════════════════════════╗");
  Serial.println("║  ESP32-CAM Détecteur de Maladies Tomate  ║");
  Serial.println("╚═══════════════════════════════════════════╝");
  Serial.println();
  
  // Configurer la LED
  pinMode(LED_GPIO_NUM, OUTPUT);
  digitalWrite(LED_GPIO_NUM, LOW);
  
  // Vérifier la PSRAM
  if (psramFound()) {
    Serial.printf("PSRAM trouvée: %d bytes libres\n", ESP.getFreePsram());
  } else {
    Serial.println("ATTENTION: PSRAM non trouvée!");
  }
  
  // Initialiser la caméra
  cameraInitialized = initCamera();
  if (!cameraInitialized) {
    Serial.println("ERREUR CRITIQUE: Caméra non initialisée!");
    return;
  }
  
  // Initialiser le modèle TF Lite
  modelInitialized = initModel();
  if (!modelInitialized) {
    Serial.println("ERREUR CRITIQUE: Modèle non initialisé!");
    return;
  }
  
  Serial.println("\nSystème prêt!");
  Serial.println("Envoyez 'c' pour capturer et analyser une image.");
  Serial.println("Envoyez 'a' pour activer l'analyse automatique.");
  Serial.println();
}

// ============================================
// Variables pour le mode automatique
// ============================================
bool autoMode = false;
unsigned long lastCapture = 0;
const unsigned long CAPTURE_INTERVAL = 5000;  // 5 secondes

// ============================================
// Loop principal
// ============================================
void loop() {
  // Vérifier l'initialisation
  if (!cameraInitialized || !modelInitialized) {
    delay(1000);
    return;
  }
  
  // Vérifier les commandes série
  if (Serial.available()) {
    char cmd = Serial.read();
    
    switch (cmd) {
      case 'c':
      case 'C':
        Serial.println("\nCapture en cours...");
        lastResult = captureAndClassify();
        displayResult(lastResult);
        break;
        
      case 'a':
      case 'A':
        autoMode = !autoMode;
        Serial.printf("Mode automatique: %s\n", autoMode ? "ACTIVÉ" : "DÉSACTIVÉ");
        break;
        
      case 's':
      case 'S':
        Serial.println("\nStatistiques système:");
        Serial.printf("  RAM libre: %d bytes\n", ESP.getFreeHeap());
        Serial.printf("  PSRAM libre: %d bytes\n", ESP.getFreePsram());
        Serial.printf("  Uptime: %lu secondes\n", millis() / 1000);
        break;
        
      case 'h':
      case 'H':
        Serial.println("\nCommandes disponibles:");
        Serial.println("  c - Capturer et analyser");
        Serial.println("  a - Activer/désactiver mode auto");
        Serial.println("  s - Afficher statistiques");
        Serial.println("  h - Aide");
        break;
    }
  }
  
  // Mode automatique
  if (autoMode && (millis() - lastCapture > CAPTURE_INTERVAL)) {
    lastCapture = millis();
    Serial.println("\n[AUTO] Capture...");
    lastResult = captureAndClassify();
    displayResult(lastResult);
  }
  
  delay(100);
}
