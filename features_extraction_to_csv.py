import os
import csv
import numpy as np
import logging
import cv2
import face_recognition

# Path of cropped faces
path_images_from_camera = "data/data_faces_from_camera/"


# Return 128D features for single image
def return_128d_features(path_img):
    img_bgr = cv2.imread(path_img)
    if img_bgr is None:
        logging.warning("Could not read image: %s", path_img)
        return None
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # Detect face locations
    face_locations = face_recognition.face_locations(img_rgb, model="hog")
    if len(face_locations) == 0:
        logging.warning("No face detected in: %s", path_img)
        return None
    # Get 128D face encodings
    encodings = face_recognition.face_encodings(img_rgb, known_face_locations=face_locations)
    if len(encodings) == 0:
        logging.warning("Could not encode face in: %s", path_img)
        return None
    logging.info("%-40s %-20s", "Image with face detected:", path_img)
    return np.array(encodings[0], dtype=float)


# Return the mean value of 128D face descriptor for person X
def return_features_mean_personX(path_face_personX):
    features_list_personX = []
    photos_list = os.listdir(path_face_personX)
    if photos_list:
        for photo in photos_list:
            logging.info("%-40s %-20s", " / Reading image:", path_face_personX + "/" + photo)
            features_128d = return_128d_features(path_face_personX + "/" + photo)
            if features_128d is None:
                continue
            features_list_personX.append(features_128d)
    else:
        logging.warning(" Warning: No images in %s/", path_face_personX)

    if features_list_personX:
        stacked = np.vstack(features_list_personX)
        features_mean_personX = np.mean(stacked, axis=0)
    else:
        features_mean_personX = np.zeros(128, dtype=float)
    return features_mean_personX


def main():
    logging.basicConfig(level=logging.INFO)
    person_list = os.listdir("data/data_faces_from_camera/")
    person_list.sort()

    with open("data/features_all.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for person in person_list:
            logging.info("%s%s", path_images_from_camera, person)
            features_mean_personX = return_features_mean_personX(path_images_from_camera + person)

            if len(person.split('_', 2)) == 2:
                person_name = person
            else:
                person_name = person.split('_', 2)[-1]

            row = [person_name] + features_mean_personX.tolist()
            writer.writerow(row)
            logging.info('\n')

        logging.info("Save all the features of faces registered into: data/features_all.csv")


if __name__ == '__main__':
    main()
