import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Tải dữ liệu CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Resize ảnh từ 32x32 lên 96x96 cho MobileNetV2
x_train = tf.image.resize(x_train, (96, 96)) / 255.0
x_test = tf.image.resize(x_test, (96, 96)) / 255.0

# Tải mô hình MobileNetV2 đã huấn luyện sẵn
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet"
)

# Đóng băng các lớp của mô hình gốc
base_model.trainable = False

# Xây dựng mô hình Transfer Learning
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])

# Biên dịch mô hình
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Huấn luyện
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

# Đánh giá
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_acc)

# Dự đoán thử
predictions = model.predict(x_test[:5])

for i in range(5):
    predicted_class = predictions[i].argmax()
    true_class = y_test[i][0]
    print(f"Ảnh {i}: Dự đoán = {predicted_class}, Nhãn thật = {true_class}")