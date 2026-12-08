import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from PIL import Image
from sklearn import svm
from sklearn.model_selection import train_test_split

from shared.ConfusionMatrix import ConfusionMatrix

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data')


class Ej2():
    """SVM classifying pixels as sky, grass or cow by their colour.

    max_pixels_per_class: keep at most that many (distinct) pixels of each class, picked at random. None keeps them
    all, which makes the grid of kernels and C slow.
    """
    def __init__(self, files_path=DATA_PATH, max_pixels_per_class=None):
        print("Ej 2")
        sky_train = Image.open(files_path + '/cielo.jpg')
        grass_train = Image.open(files_path + '/pasto.jpg')
        cow_train = Image.open(files_path + '/vaca.jpg')
        self.image_test = Image.open(files_path + '/cow.jpg')
        self.google_image = Image.open(files_path + '/cows_google.jpg')

        pixels = []
        classes = []
        for image, clazz in [(sky_train, 'Sky'), (grass_train, 'Grass'), (cow_train, 'Cow')]:
            # Each distinct colour once, for every class
            class_pixels = sorted(set(self.get_pixels(image)))
            if max_pixels_per_class is not None and len(class_pixels) > max_pixels_per_class:
                chosen = np.random.choice(len(class_pixels), max_pixels_per_class, replace=False)
                class_pixels = [class_pixels[i] for i in sorted(chosen)]
            pixels += class_pixels
            classes += [clazz] * len(class_pixels)

        self.df = pd.DataFrame({'Pixel': pixels, 'Class': classes})
        self.clf = None

    def get_pixels(self, image):
        pixels = []
        for x in range(image.size[0]):
            for y in range(image.size[1]):
                pixels.append(image.getpixel((x, y)))
        return pixels

    def run(self, kernels=('linear', 'poly', 'rbf'), cs=(0.001, 0.01, 0.1, 1, 10)):
        x = list(self.df['Pixel'])
        y = list(self.df['Class'])
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=15)  # 80% training and 20% test
        # The kernel and C are chosen on a validation set, so that the test set measures the chosen model only
        x_fit, x_validation, y_fit, y_validation = train_test_split(x_train, y_train, test_size=0.25, random_state=15)
        # kernels: can't use precomputed because input is not a square matrix, sigmoid very bad and waste a lot of time, not worth
        errors = {}

        for kernel in kernels:
            errors[kernel] = {}
            for c in cs:
                print(kernel, c)
                self.train(x_fit, y_fit, kernel, c)
                print('Training done')
                errors[kernel][c] = self.test(x_validation, y_validation)
            cs_, errors_ = zip(*errors[kernel].items())
            plt.plot(cs_, errors_)
            plt.scatter(cs_, errors_, label=kernel)
        plt.title("Errores de validación a distintos Kernels y C")
        plt.xlabel("C")
        plt.ylabel("Error")
        plt.xscale('log')
        plt.legend()
        plt.show()

        min_error = None
        best_kernel = None
        best_c = None
        for kernel in kernels:
            for c in cs:
                error = errors[kernel][c]
                if min_error is None or error < min_error:
                    min_error = error
                    best_kernel = kernel
                    best_c = c

        print(f'Best: kernel {best_kernel}, C {best_c} (validation error {min_error})')
        self.train(x_train, y_train, best_kernel, best_c)
        print('Test error:', self.test(x_test, y_test))
        self.classify_image(self.image_test, out_path=f'out_{best_kernel}_{best_c}.png')
        self.classify_image(self.google_image, out_path=f'out_{best_kernel}_{best_c}_google.png')
        return best_kernel, best_c

    def train(self, x_train, y_train, kernel='linear', C=1):
        self.clf = svm.SVC(kernel=kernel, C=C)
        self.clf.fit(x_train, y_train)

    def test(self, x_test, y_test):
        """Returns the error: the share of pixels classified wrong."""
        ys_predicted = self.clf.predict(x_test)
        cm = ConfusionMatrix(['Cow', 'Grass', 'Sky'])
        for y, y_expected in zip(ys_predicted, y_test):
            cm.add_result(y_expected, y)
        print(cm)
        print('Accuracy:', cm.accuracy())
        return cm.error()

    def classify_image(self, image, out_path='out.png'):
        image_pixels = [list(pixel) for pixel in self.get_pixels(image)]

        #Predict the response for test dataset
        y_pred = np.array(self.clf.predict(image_pixels))
        y_pred = np.reshape(y_pred, image.size)
        output_image_pixels = np.empty((image.size[0], image.size[1], 3), dtype=np.uint8)
        for row in range(len(y_pred)):
            for column in range(len(y_pred[row])):
                output_image_pixels[row][column] = self.class_to_color(y_pred[row][column])

        img = Image.fromarray(output_image_pixels, 'RGB')
        img = img.transpose(Image.TRANSPOSE)
        img.save(out_path)

    def class_to_color(self, clazz):
        if clazz == 'Sky':
            return (0, 0, 255)
        elif clazz == 'Grass':
            return (0, 255, 0)
        elif clazz == 'Cow':
            return (123, 63, 0)
        else:
            return (0, 0, 0)
