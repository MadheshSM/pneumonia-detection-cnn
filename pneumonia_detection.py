# ==============================
# Step 1: Install Required Libraries
# ==============================

# Run this only if libraries are not installed
# !pip install tensorflow keras scipy glob2


# ==============================
# Step 2: Import Required Modules
# ==============================

from keras.models import Model
from keras.layers import Flatten, Dense
from keras.applications.vgg16 import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.preprocessing import image
from keras.models import load_model
from keras.applications.vgg16 import preprocess_input
from glob import glob
import numpy as np
import os


# ==============================
# Step 3: Define Image Shape and Dataset Paths
# ==============================

IMAGESHAPE = [224, 224, 3]

training_data = 'chest_xray/train'
testing_data = 'chest_xray/test'


# ==============================
# Step 4: Load VGG16 Model
# ==============================

vgg_model = VGG16(
    input_shape=IMAGESHAPE,
    weights='imagenet',
    include_top=False
)


# ==============================
# Step 5: Freeze Pretrained Layers
# ==============================

for each_layer in vgg_model.layers:
    each_layer.trainable = False


# ==============================
# Step 6: Count Number of Classes
# ==============================

classes = glob('chest_xray/train/*')
print("Classes Found:", classes)


# ==============================
# Step 7: Add Custom Layers
# ==============================

flatten_layer = Flatten()(vgg_model.output)
prediction = Dense(len(classes), activation='softmax')(flatten_layer)


# ==============================
# Step 8: Create Final Model
# ==============================

final_model = Model(inputs=vgg_model.input, outputs=prediction)
final_model.summary()


# ==============================
# Step 9: Compile Model
# ==============================

final_model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


# ==============================
# Step 10: Data Augmentation
# ==============================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

testing_datagen = ImageDataGenerator(rescale=1./255)


# ==============================
# Step 11: Load Training Data
# ==============================

training_set = train_datagen.flow_from_directory(
    training_data,
    target_size=(224, 224),
    batch_size=4,
    class_mode='categorical'
)


# ==============================
# Step 12: Load Testing Data
# ==============================

test_set = testing_datagen.flow_from_directory(
    testing_data,
    target_size=(224, 224),
    batch_size=4,
    class_mode='categorical'
)


# ==============================
# Step 13: Train the Model
# ==============================

fitted_model = final_model.fit(
    training_set,
    validation_data=test_set,
    epochs=5,
    steps_per_epoch=len(training_set),
    validation_steps=len(test_set)
)


# ==============================
# Step 14: Save Model
# ==============================

final_model.save('our_model.h5')
print("Model Saved Successfully!")


# ==============================
# Step 15: Load Model and Predict
# ==============================

model = load_model('our_model.h5')

img = image.load_img(
    'chest_xray/test/PNEUMONIA/person100_bacteria_480.jpeg',
    target_size=(224, 224)
)

imagee = image.img_to_array(img)
imagee = np.expand_dims(imagee, axis=0)

img_data = preprocess_input(imagee)

prediction = model.predict(img_data)

if prediction[0][0] > prediction[0][1]:
    print("Person is safe.")
else:
    print("Person is affected with Pneumonia.")

print("Predictions:", prediction)
