import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from PIL import Image
import pickle

# 1. Load Dataset (numeric folders by class)
data_dir = "../dataset_gurmukhi"  # adjust path if needed
# images = []
# labels = []

# for folder in os.listdir(data_dir):
#     folder_path = os.path.join(data_dir, folder)
#     if os.path.isdir(folder_path):
#         for file in os.listdir(folder_path):
#             img_path = os.path.join(folder_path, file)
#             try:
#                 img = Image.open(img_path).convert('L')  # grayscale
#                 img = img.resize((28,28))               # resize to 28x28
#                 img_array = np.array(img) / 255.0       # normalize
#                 images.append(img_array)
#                 labels.append(folder)                   # numeric folder name as label
#             except:
#                 continue

# images = np.array(images).reshape(-1,28,28,1)

# # 2. Encode numeric labels
# encoder = LabelEncoder()
# labels_encoded = encoder.fit_transform(labels)

# # Save encoder for GUI use later
# os.makedirs("../models/gurmukhi", exist_ok=True)
# with open("../models/gurmukhi/label_encoder.pkl", "wb") as f:
#     pickle.dump(encoder, f)

# 3. Train-test split
# x_train, x_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42)

# 4. Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)
datagen.fit(x_train)

# 5. Build CNN Model
num_classes = len(np.unique(labels_encoded))

model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation='softmax')
])

# 6. Compile
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 7. Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint("../models/gurmukhi/best_gurmukhi_model.h5", save_best_only=True)

# 8. Train
model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=40,
    validation_data=(x_test, y_test),
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# 9. Save final model
model.save("../models/gurmukhi/gurmukhi_model.h5")

# 10. Evaluate
loss, acc = model.evaluate(x_test, y_test)
print("Final Test Accuracy:", acc)

# 11. Predict example
predictions = model.predict(x_test)
plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {encoder.inverse_transform([np.argmax(predictions[0])])[0]}")
plt.show()
