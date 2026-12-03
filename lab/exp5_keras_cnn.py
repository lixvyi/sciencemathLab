# -*- coding: utf-8 -*-
"""
实验五 基于 Keras 卷积神经网络实现手写数字识别
运行环境：Ubuntu 18.04 + Anaconda + TensorFlow + Keras
指导书要求将 mnist.py、cache.py、download.py、dataset.py 放在同一目录。
"""

import math
import os

# 指导书在 Jupyter 中使用 %matplotlib inline。
# 本程序在 Ubuntu 终端中运行，把每一幅图保存为文件，便于写入实验报告。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from mnist import MNIST
from tensorflow.python.keras.models import Sequential, Model, load_model
from tensorflow.python.keras.layers import (
    InputLayer, Input, Reshape, MaxPooling2D, Conv2D, Dense, Flatten,
)
# TensorFlow 2.11 把 Adam 放在 optimizer_v2 里，optimizers.py 不再直接导出 Adam。
from tensorflow.python.keras.optimizer_v2.adam import Adam
from tensorflow.python.keras import backend as K

np.random.seed(1)
tf.random.set_seed(1)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def save_show(name):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=120)
    print("saved", path)
    plt.close()


# ---------------------------------------------------------------------------
# 1.2 载入数据
# ---------------------------------------------------------------------------
print("===== 1.2 载入 MNIST =====")
data = MNIST(data_dir="data/MNIST/")

# ---------------------------------------------------------------------------
# 1.3 配置神经网络参数
# 指导书写的是 data.num_channel。数据集类里的属性名是 num_channels，
# mnist.py 中已增加同名别名，因此下面这一行与指导书保持一致。
# ---------------------------------------------------------------------------
img_size = data.img_size
img_size_flat = data.img_size_flat
img_shape = data.img_shape
img_shape_full = data.img_shape_full
num_classes = data.num_classes
num_channels = data.num_channel

print("===== 1.3 网络参数 =====")
print(img_size)
print(img_size_flat)
print(img_shape)
print(img_shape_full)
print(num_classes)
print(num_channels)


# ---------------------------------------------------------------------------
# 1.4 绘制图像的辅助函数
# ---------------------------------------------------------------------------
def plot_images(images, cls_true, cls_pred=None, filename="plot_images.png"):
    assert len(images) == len(cls_true) == 9
    fig, axes = plt.subplots(3, 3)
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].reshape(img_shape), cmap="binary")
        if cls_pred is None:
            xlabel = "True: {0}".format(cls_true[i])
        else:
            xlabel = "True: {0}, Pred: {1}".format(cls_true[i], cls_pred[i])
        ax.set_xlabel(xlabel)
        ax.set_xticks([])
        ax.set_yticks([])
    save_show(filename)


print("===== 1.4 测试集前 9 张图片 =====")
plot_images(
    images=data.x_test[0:9],
    cls_true=data.y_test_cls[0:9],
    filename="01_test_first9.png",
)


# ---------------------------------------------------------------------------
# 1.5 绘制错误分类图像的辅助函数
# 指导书参考代码里 plot_images 的括号写成了中文括号，这里改成正确调用。
# ---------------------------------------------------------------------------
def plot_example_errors(cls_pred, correct, filename="errors.png"):
    incorrect = (correct == False)
    images = data.x_test[incorrect]
    cls_pred = cls_pred[incorrect]
    cls_true = data.y_test_cls[incorrect]
    plot_images(
        images=images[0:9],
        cls_true=cls_true[0:9],
        cls_pred=cls_pred[0:9],
        filename=filename,
    )


def show_first9(model, filename):
    images = data.x_test[0:9]
    cls_true = data.y_test_cls[0:9]
    y_pred = model.predict(images)
    cls_pred = np.argmax(y_pred, axis=1)
    print("true", cls_true)
    print("pred", cls_pred)
    plot_images(images=images, cls_true=cls_true, cls_pred=cls_pred, filename=filename)
    return cls_pred


def show_errors(model, filename):
    y_pred = model.predict(data.x_test)
    cls_pred = np.argmax(y_pred, axis=1)
    correct = (cls_pred == data.y_test_cls)
    print("test accuracy from argmax", np.mean(correct))
    plot_example_errors(cls_pred=cls_pred, correct=correct, filename=filename)


def print_eval(model, x, y):
    result = model.evaluate(x, y, verbose=1)
    for name, value in zip(model.metrics_names, result):
        print(name, value)
    return result


def build_cnn(sequential=True):
    """按指导书搭建两层卷积 + 两层全连接的网络。"""
    if sequential:
        model = Sequential()
        model.add(InputLayer(input_shape=(img_size_flat,)))
        model.add(Reshape(img_shape_full))
        model.add(Conv2D(kernel_size=5, strides=1, filters=16, padding="same",
                         activation="relu", name="layer_conv1"))
        model.add(MaxPooling2D(pool_size=2, strides=2))
        model.add(Conv2D(kernel_size=5, strides=1, filters=36, padding="same",
                         activation="relu", name="layer_conv2"))
        model.add(MaxPooling2D(pool_size=2, strides=2))
        model.add(Flatten())
        model.add(Dense(128, activation="relu"))
        model.add(Dense(num_classes, activation="softmax"))
        return model

    inputs = Input(shape=(img_size_flat,))
    net = inputs
    net = Reshape(img_shape_full)(net)
    net = Conv2D(kernel_size=5, strides=1, filters=16, padding="same",
                 activation="relu", name="layer_conv1")(net)
    net = MaxPooling2D(pool_size=2, strides=2)(net)
    net = Conv2D(kernel_size=5, strides=1, filters=36, padding="same",
                 activation="relu", name="layer_conv2")(net)
    net = MaxPooling2D(pool_size=2, strides=2)(net)
    net = Flatten()(net)
    net = Dense(128, activation="relu")(net)
    net = Dense(num_classes, activation="softmax")(net)
    outputs = net
    return Model(inputs=inputs, outputs=outputs)


# ---------------------------------------------------------------------------
# 2. 序列模型
# ---------------------------------------------------------------------------
print("===== 2.1 序列模型 =====")
model = build_cnn(sequential=True)

print("===== 2.2 编译，Adam lr=1e-3 =====")
optimizer = Adam(lr=1e-3)
model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])

print("===== 2.3 训练 epochs=1 batch_size=128 =====")
model.fit(data.x_train, data.y_train, epochs=1, batch_size=128)

print("===== 2.4 测试集评估 =====")
print_eval(model, data.x_test, data.y_test)

print("===== 2.5 预测测试集前 9 张 =====")
show_first9(model, "02_seq_pred9.png")

print("===== 2.6 序列模型错分样本 =====")
show_errors(model, "03_seq_errors.png")


# ---------------------------------------------------------------------------
# 3. 功能模型
# ---------------------------------------------------------------------------
print("===== 3.1 功能模型 =====")
model2 = build_cnn(sequential=False)

print("===== 3.2 编译，optimizer=rmsprop =====")
model2.compile(optimizer="rmsprop", loss="categorical_crossentropy", metrics=["accuracy"])

print("===== 3.3 训练 epochs=1 batch_size=128 =====")
model2.fit(data.x_train, data.y_train, epochs=1, batch_size=128)

print("===== 3.4 测试集评估 =====")
print_eval(model2, data.x_test, data.y_test)

print("===== 3.5 功能模型错分样本 =====")
show_errors(model2, "04_func_errors.png")


# ---------------------------------------------------------------------------
# 4. 保存、删除、加载
# ---------------------------------------------------------------------------
print("===== 4.1 保存 model2 =====")
path_model = "model.keras"
model2.save(path_model)
print("saved model", os.path.abspath(path_model), "size", os.path.getsize(path_model))

print("===== 4.2 删除 model2 =====")
del model2

print("===== 4.3 加载为 model3 =====")
model3 = load_model(path_model)

print("===== 4.4 model3 预测测试集前 9 张 =====")
show_first9(model3, "05_loaded_pred9.png")


# ---------------------------------------------------------------------------
# 5. 权重和输出可视化
# ---------------------------------------------------------------------------
def plot_conv_weights(weights, input_channel=0, filename="weights.png"):
    w_min = np.min(weights)
    w_max = np.max(weights)
    num_filters = weights.shape[3]
    num_grids = math.ceil(math.sqrt(num_filters))
    fig, axes = plt.subplots(num_grids, num_grids)
    for i, ax in enumerate(axes.flat):
        if i < num_filters:
            img = weights[:, :, input_channel, i]
            ax.imshow(img, vmin=w_min, vmax=w_max, interpolation="nearest", cmap="seismic")
        ax.set_xticks([])
        ax.set_yticks([])
    save_show(filename)


def plot_conv_output(values, filename="conv_out.png"):
    num_filters = values.shape[3]
    num_grids = math.ceil(math.sqrt(num_filters))
    fig, axes = plt.subplots(num_grids, num_grids)
    for i, ax in enumerate(axes.flat):
        if i < num_filters:
            img = values[0, :, :, i]
            ax.imshow(img, interpolation="nearest", cmap="binary")
        ax.set_xticks([])
        ax.set_yticks([])
    save_show(filename)


def plot_image(image, filename="image.png"):
    plt.imshow(image.reshape(img_shape), interpolation="nearest", cmap="binary")
    save_show(filename)


print("===== 5.2 model3.summary =====")
model3.summary()
layer_input = model3.layers[0]
layer_conv1 = model3.layers[2]
layer_conv2 = model3.layers[4]
print("layer_input", layer_input.name)
print("layer_conv1", layer_conv1.name)
print("layer_conv2", layer_conv2.name)

print("===== 5.3 卷积权重 =====")
weights_conv1 = layer_conv1.get_weights()[0]
print("conv1 weights", weights_conv1.shape)
plot_conv_weights(weights=weights_conv1, input_channel=0, filename="06_weights_conv1.png")
weights_conv2 = layer_conv2.get_weights()[0]
print("conv2 weights", weights_conv2.shape)
plot_conv_weights(weights=weights_conv2, input_channel=0, filename="07_weights_conv2.png")

print("===== 5.5 测试集第一张图片 =====")
image1 = data.x_test[0]
print("image1 label", data.y_test_cls[0], "shape", image1.shape)
plot_image(image1, filename="08_image1.png")

print("===== 5.6 K.function 获取卷积层 1 输出 =====")
output_conv1 = K.function(inputs=[layer_input.input], outputs=[layer_conv1.output])
# TensorFlow 2.11 里 K.function 直接调用 Model，必须传入形状 (1, 784)。
image_batch = np.array([image1])
layer_output1 = output_conv1(image_batch)[0]
print(layer_output1.shape)
plot_conv_output(values=layer_output1, filename="09_output_conv1.png")

print("===== 5.7 Model 获取卷积层 2 输出 =====")
output_conv2 = Model(inputs=layer_input.input, outputs=layer_conv2.output)
layer_output2 = output_conv2.predict(image_batch)
print(layer_output2.shape)
plot_conv_output(values=layer_output2, filename="10_output_conv2.png")

print("===== 实验五全部步骤完成 =====")
