import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

print("="*60)
print("CORAL REEF HEALTH CLASSIFICATION - TRAINING SCRIPT")
print("="*60)

# ============================================
# CONFIGURATION
# ============================================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
NUM_CLASSES = 2

DATA_DIR = 'data'
MODEL_DIR = 'models'

# Create models directory
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"\n✓ Configuration loaded")
print(f"  - Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  - Batch size: {BATCH_SIZE}")
print(f"  - Epochs: {EPOCHS}")
print(f"  - GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# ============================================
# ORGANIZE DATASET INTO TRAIN/VAL/TEST
# ============================================
def organize_dataset():
    """Split dataset into train/validation/test sets"""
    
    classes = ['Healthy', 'Bleached']
    splits = ['train', 'validation', 'test']
    
    # Check if already organized
    if os.path.exists(f'{DATA_DIR}/train'):
        print(f"\n✓ Dataset already organized!")
        return
    
    print(f"\n📂 Organizing dataset...")
    
    # Create split directories
    for split in splits:
        for cls in classes:
            Path(f'{DATA_DIR}/{split}/{cls}').mkdir(parents=True, exist_ok=True)
    
    # Process each class
    for cls in classes:
        # Find all images
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(list(Path(f'{DATA_DIR}/{cls}').glob(ext)))
        
        if len(image_files) == 0:
            print(f"  ⚠️  WARNING: No images found in {DATA_DIR}/{cls}/")
            continue
        
        # Split: 70% train, 15% validation, 15% test
        train_imgs, temp_imgs = train_test_split(
            image_files, 
            train_size=0.7, 
            random_state=42
        )
        val_imgs, test_imgs = train_test_split(
            temp_imgs, 
            train_size=0.5, 
            random_state=42
        )
        
        # Copy files to respective folders
        for img in train_imgs:
            shutil.copy2(img, f'{DATA_DIR}/train/{cls}/')
        for img in val_imgs:
            shutil.copy2(img, f'{DATA_DIR}/validation/{cls}/')
        for img in test_imgs:
            shutil.copy2(img, f'{DATA_DIR}/test/{cls}/')
        
        print(f"  ✓ {cls}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")
    
    print(f"\n✓ Dataset organization complete!\n")

# Organize dataset
organize_dataset()

# ============================================
# DATA GENERATORS WITH AUGMENTATION
# ============================================
print("="*60)
print("LOADING DATA")
print("="*60)

# Training data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

# Validation and test data (only rescaling)
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Create generators
train_generator = train_datagen.flow_from_directory(
    f'{DATA_DIR}/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_test_datagen.flow_from_directory(
    f'{DATA_DIR}/validation',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = val_test_datagen.flow_from_directory(
    f'{DATA_DIR}/test',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"\n✓ Data loaded successfully!")
print(f"  - Training samples: {train_generator.samples}")
print(f"  - Validation samples: {val_generator.samples}")
print(f"  - Test samples: {test_generator.samples}")
print(f"  - Classes: {list(train_generator.class_indices.keys())}")

# ============================================
# BUILD CNN MODEL
# ============================================
print("\n" + "="*60)
print("BUILDING MODEL")
print("="*60)

def create_model():
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same', 
               input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.2),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.2),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.3),
        
        # Block 4
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.3),
        
        # Dense layers
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

model = create_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

print("\n✓ Model created successfully!")
print("\nModel Architecture:")
model.summary()

# ============================================
# CALLBACKS
# ============================================
print("\n" + "="*60)
print("SETTING UP CALLBACKS")
print("="*60)

checkpoint = ModelCheckpoint(
    f'{MODEL_DIR}/coral_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1,
    mode='max'
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=4,
    min_lr=0.00001,
    verbose=1
)

print("✓ Callbacks configured")
print("  - ModelCheckpoint: Saves best model")
print("  - EarlyStopping: Stops if no improvement for 8 epochs")
print("  - ReduceLROnPlateau: Reduces learning rate when stuck")

# ============================================
# TRAIN MODEL
# ============================================
print("\n" + "="*60)
print("STARTING TRAINING")
print("="*60)
print("\nThis may take 15-30 minutes depending on your hardware...")
print("Grab a coffee! ☕\n")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

# ============================================
# EVALUATE ON TEST SET
# ============================================
print("\n" + "="*60)
print("EVALUATING MODEL ON TEST SET")
print("="*60)

test_results = model.evaluate(test_generator, verbose=1)
test_loss = test_results[0]
test_accuracy = test_results[1]

print(f"\n✓ Test Results:")
print(f"  - Test Accuracy: {test_accuracy*100:.2f}%")
print(f"  - Test Loss: {test_loss:.4f}")

# ============================================
# PLOT TRAINING HISTORY
# ============================================
print("\n" + "="*60)
print("GENERATING TRAINING PLOTS")
print("="*60)

plt.style.use('seaborn-v0_8-darkgrid')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Accuracy
axes[0, 0].plot(history.history['accuracy'], label='Training', linewidth=2, color='#3b82f6')
axes[0, 0].plot(history.history['val_accuracy'], label='Validation', linewidth=2, color='#ef4444')
axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss
axes[0, 1].plot(history.history['loss'], label='Training', linewidth=2, color='#3b82f6')
axes[0, 1].plot(history.history['val_loss'], label='Validation', linewidth=2, color='#ef4444')
axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Precision
axes[1, 0].plot(history.history['precision'], label='Training', linewidth=2, color='#10b981')
axes[1, 0].plot(history.history['val_precision'], label='Validation', linewidth=2, color='#f59e0b')
axes[1, 0].set_title('Model Precision', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Recall
axes[1, 1].plot(history.history['recall'], label='Training', linewidth=2, color='#10b981')
axes[1, 1].plot(history.history['val_recall'], label='Validation', linewidth=2, color='#f59e0b')
axes[1, 1].set_title('Model Recall', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Recall')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("\n✓ Training plots saved as 'training_history.png'")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*60)
print("TRAINING COMPLETE! 🎉")
print("="*60)
print(f"\n✓ Model saved to: {MODEL_DIR}/coral_model.h5")
print(f"✓ Final Training Accuracy: {history.history['accuracy'][-1]*100:.2f}%")
print(f"✓ Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
print(f"✓ Test Accuracy: {test_accuracy*100:.2f}%")
print(f"\n✓ Training history plot saved")
print("\n" + "="*60)
print("NEXT STEP: Run 'streamlit run app.py' to use the web interface")
print("="*60 + "\n")