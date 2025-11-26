import gdown
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

gdown.download('https://storage.yandexcloud.net/quiz-bot-vlavsa/me.jpg')
gdown.download(
    'https://storage.yandexcloud.net/quiz-bot-vlavsa/sunglasses.jpg')

celebrity_image = cv.imread('./me.jpg')
sunglasses_img = cv.imread('./sunglasses.jpg')


def blur_face(img):
    (h, w) = img.shape[:2]
    dW = int(w / 3.0)
    dH = int(h / 3.0)
    if dW % 2 == 0:
        dW -= 1
    if dH % 2 == 0:
        dH -= 1
    return cv.GaussianBlur(img, (dW, dH), 0)


# Возвращает маски[маска лица без глаз, маска глаз]
def build_an_eye_mask(face_box, classifier):
    arr_eyes = []
    eyes = classifier.detectMultiScale(face_box)

    for eye in eyes[:2]:
        x_eye, y_eye, w_eye, h_eye = eye
        face = face_box.copy()

        box = np.zeros(face.shape[:2], dtype='uint8')

        center = (int(x_eye + 0.5*w_eye), int(y_eye + 0.5*h_eye))
        radius = int(0.3 * (w_eye + h_eye))
        color = (255, 255, 255)
        thickness = -1

        circle_eye = cv.circle(box, center, radius, color, thickness)
        arr_eyes.append(circle_eye)

    mask = cv.bitwise_or(arr_eyes[0], arr_eyes[1])
    mask_inv = cv.bitwise_not(mask)

    return [mask, mask_inv]


def build_a_mask_of_glasses(face_box, box_shape, img_glasses, classifier):
    face = face_box
    eyes = classifier.detectMultiScale(face)

    eyes_x = int(eyes[0, 0]-40)
    eyes_y = int(eyes[0, 1]) - 20
    eyes_w = int((eyes[1, 0] + eyes[1, 2]) - eyes_x) + 40
    eyes_h = int((eyes[1, 1] + eyes[1, 3]) - eyes_y) + 40


    eyes_img = face[eyes_y: eyes_y+eyes_h, eyes_x:eyes_x+eyes_w]

    glasses_mask_small = cv.resize(
        img_glasses, (eyes_w, eyes_h), interpolation=cv.INTER_AREA)

    gray_mask = cv.cvtColor(glasses_mask_small, cv.COLOR_BGR2GRAY)
    ret, mask = cv.threshold(gray_mask, 50, 255, cv.THRESH_BINARY_INV)

    mask_inv = cv.bitwise_not(mask)

    return [mask, mask_inv, glasses_mask_small, eyes_img, [eyes_x, eyes_y, eyes_w, eyes_h]]


def merging_masks(img, box, mask1, mask2):
    x, y, width, height = box

    img[y:y+height, x:x+width] = cv.add(mask1, mask2)
    return img


def main():

    img_copy_blur = celebrity_image.copy()
    img_copy_glasses = celebrity_image.copy()

    classifier_face = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml")
    classifier_eye = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_eye.xml")

    bboxes = classifier_face.detectMultiScale(
        celebrity_image, scaleFactor=2, minNeighbors=3, minSize=(100, 70))

    for box in bboxes:


        x, y, width, height = box
        face = celebrity_image[y:y+height, x:x+width]
        face_glasses = img_copy_glasses[y:y+height, x:x+width]
        mask_face, mask_eyes = build_an_eye_mask(face.copy(), classifier_eye)

        masked_blur_face = cv.bitwise_and(blur_face(face.copy()), blur_face(
            face.copy()), mask=mask_eyes)  # Заблюренное лицо без глаз
        masked_eyes = cv.bitwise_and(
            face.copy(), face.copy(), mask=mask_face)  # Глаза

        masked_face = cv.bitwise_and(face.copy(), face.copy())

        img_blur = merging_masks(
            img_copy_blur, box, masked_blur_face, masked_eyes)

        mask, mask_inv, glasses_mask_small, eyes_img, [
            eyes_x, eyes_y, eyes_w, eyes_h] = build_a_mask_of_glasses(face_glasses, box, sunglasses_img, classifier_eye)

        masked_galsses = cv.bitwise_and(
            glasses_mask_small, glasses_mask_small, mask=mask)
        masked_face = cv.bitwise_and(eyes_img, eyes_img, mask=mask_inv)

        img_glasses = face_glasses[eyes_y: eyes_y+eyes_h, eyes_x:eyes_x +
                           eyes_w] = cv.add(masked_galsses, masked_face)
        cv.ellipse(celebrity_image, (int(x+(width/2)), int(y+(height/2))), (int(width/3)+20,int(height/2)+20), 0, 0, 360, (0, 0, 255), 2)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 8))
        ax1.imshow(cv.cvtColor(celebrity_image, cv.COLOR_BGR2RGB))
        ax1.xaxis.set_ticks([])
        ax1.yaxis.set_ticks([])
        ax1.set_title('Original')

        ax2.imshow(cv.cvtColor(img_blur, cv.COLOR_BGR2RGB))
        ax2.xaxis.set_ticks([])
        ax2.yaxis.set_ticks([])
        ax2.set_title('Blur face')

        ax3.imshow(cv.cvtColor(img_copy_glasses, cv.COLOR_BGR2RGB))
        ax3.xaxis.set_ticks([])
        ax3.yaxis.set_ticks([])
        ax3.set_title('Face with sunglasses')

        plt.show()


main()

