import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("model.h5")

img_path = "test24.jpeg"
img = image.load_img(img_path, target_size=(64,64))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]
print(f"Model Tahmini Değeri: {prediction}")

if prediction > 0.027:
    print("Tahmin: Gözlük YOK")
else:
    print("Tahmin: Gözlük VAR")