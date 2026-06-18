import face_recognition
import numpy as np
import cv2
import os
import csv
import time
import logging
import sqlite3
import datetime

# Create a connection to the database
conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

# Create a table for attendance
table_name = "attendance"
create_table_sql = f"CREATE TABLE IF NOT EXISTS {table_name} (name TEXT, time TEXT, date DATE, UNIQUE(name, date))"
cursor.execute(create_table_sql)
conn.commit()
conn.close()


class Face_Recognizer:
    def __init__(self):
        self.font = cv2.FONT_ITALIC

        # FPS
        self.frame_time = 0
        self.frame_start_time = 0
        self.fps = 0
        self.fps_show = 0
        self.start_time = time.time()

        # cnt for frame
        self.frame_cnt = 0

        # Save the features of faces in the database
        self.face_features_known_list = []
        self.face_name_known_list = []

        # List to save centroid positions of ROI in frame N-1 and N
        self.last_frame_face_centroid_list = []
        self.current_frame_face_centroid_list = []

        # List to save names of objects in frame N-1 and N
        self.last_frame_face_name_list = []
        self.current_frame_face_name_list = []

        # cnt for faces in frame N-1 and N
        self.last_frame_face_cnt = 0
        self.current_frame_face_cnt = 0

        # Save the e-distance for faceX when recognizing
        self.current_frame_face_X_e_distance_list = []

        # Save the positions and names of current faces captured
        self.current_frame_face_position_list = []
        self.current_frame_face_feature_list = []

        self.last_current_frame_centroid_e_distance = 0

        self.reclassify_interval_cnt = 0
        self.reclassify_interval = 10

    def get_face_database(self):
        if os.path.exists("data/features_all.csv"):
            with open("data/features_all.csv", newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    name = row[0]
                    self.face_name_known_list.append(name)
                    features = []
                    for val in row[1:129]:
                        try:
                            features.append(float(val))
                        except Exception:
                            features.append(0.0)
                    self.face_features_known_list.append(np.array(features, dtype=float))
            logging.info("Faces in Database: %d", len(self.face_features_known_list))
            return 1
        else:
            logging.warning("'features_all.csv' not found!")
            return 0

    def update_fps(self):
        now = time.time()
        if str(self.start_time).split(".")[0] != str(now).split(".")[0]:
            self.fps_show = self.fps
        self.start_time = now
        self.frame_time = now - self.frame_start_time
        self.fps = 1.0 / self.frame_time
        self.frame_start_time = now

    @staticmethod
    def return_euclidean_distance(feature_1, feature_2):
        feature_1 = np.array(feature_1)
        feature_2 = np.array(feature_2)
        dist = np.sqrt(np.sum(np.square(feature_1 - feature_2)))
        return dist

    def centroid_tracker(self):
        for i in range(len(self.current_frame_face_centroid_list)):
            e_distance_list = []
            for j in range(len(self.last_frame_face_centroid_list)):
                e_dist = self.return_euclidean_distance(
                    self.current_frame_face_centroid_list[i],
                    self.last_frame_face_centroid_list[j])
                e_distance_list.append(e_dist)
            last_frame_num = e_distance_list.index(min(e_distance_list))
            self.current_frame_face_name_list[i] = self.last_frame_face_name_list[last_frame_num]

    def draw_note(self, img_rd):
        cv2.putText(img_rd, "Face Recognizer with Deep Learning", (20, 40), self.font, 1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img_rd, "Frame:  " + str(self.frame_cnt), (20, 100), self.font, 0.8, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img_rd, "FPS:    " + str(self.fps.__round__(2)), (20, 130), self.font, 0.8, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img_rd, "Faces:  " + str(self.current_frame_face_cnt), (20, 160), self.font, 0.8, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img_rd, "Q: Quit", (20, 450), self.font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

        for i in range(len(self.current_frame_face_name_list)):
            if i < len(self.current_frame_face_centroid_list):
                img_rd = cv2.putText(img_rd, "Face_" + str(i + 1),
                                     tuple([int(self.current_frame_face_centroid_list[i][0]),
                                            int(self.current_frame_face_centroid_list[i][1])]),
                                     self.font, 0.8, (255, 190, 0), 1, cv2.LINE_AA)

    def attendance(self, name):
        current_date = datetime.datetime.now().strftime('%Y-%m-%d')
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM attendance WHERE name = ? AND date = ?", (name, current_date))
        existing_entry = cursor.fetchone()
        if existing_entry:
            print(f"{name} is already marked as present for {current_date}")
        else:
            current_time = datetime.datetime.now().strftime('%H:%M:%S')
            cursor.execute("INSERT INTO attendance (name, time, date) VALUES (?, ?, ?)", (name, current_time, current_date))
            conn.commit()
            print(f"{name} marked as present for {current_date} at {current_time}")
        conn.close()

    def process(self, stream):
        if self.get_face_database():
            while stream.isOpened():
                self.frame_cnt += 1
                flag, img_rd = stream.read()
                if not flag or img_rd is None:
                    logging.warning("No frame captured.")
                    break
                kk = cv2.waitKey(1)

                # --- FIXED: Use face_recognition for detection + recognition ---
                rgb_frame = cv2.cvtColor(img_rd, cv2.COLOR_BGR2RGB)
                small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)
                face_locations = face_recognition.face_locations(small_frame, model="hog")
                # Scale back up
                face_locations = [(t*2, r*2, b*2, l*2) for (t, r, b, l) in face_locations]

                self.last_frame_face_cnt = self.current_frame_face_cnt
                self.current_frame_face_cnt = len(face_locations)
                self.last_frame_face_name_list = self.current_frame_face_name_list[:]
                self.last_frame_face_centroid_list = self.current_frame_face_centroid_list
                self.current_frame_face_centroid_list = []

                if (self.current_frame_face_cnt == self.last_frame_face_cnt) and \
                        (self.reclassify_interval_cnt != self.reclassify_interval):

                    self.current_frame_face_position_list = []

                    if "unknown" in self.current_frame_face_name_list:
                        self.reclassify_interval_cnt += 1

                    if self.current_frame_face_cnt != 0:
                        for (top, right, bottom, left) in face_locations:
                            x, y, w, h = left, top, right - left, bottom - top
                            self.current_frame_face_position_list.append((x, int(y + h + h / 4)))
                            self.current_frame_face_centroid_list.append([int(x + w / 2), int(y + h / 2)])
                            cv2.rectangle(img_rd, (x, y), (x + w, y + h), (255, 255, 255), 2)

                    if self.current_frame_face_cnt != 1:
                        self.centroid_tracker()

                    for i in range(self.current_frame_face_cnt):
                        if i < len(self.current_frame_face_position_list):
                            label = self.current_frame_face_name_list[i] if i < len(self.current_frame_face_name_list) else "unknown"
                            color = (0, 255, 0) if label != "unknown" else (0, 0, 255)
                            cv2.putText(img_rd, label,
                                        self.current_frame_face_position_list[i],
                                        self.font, 0.8, color, 1, cv2.LINE_AA)
                    self.draw_note(img_rd)

                else:
                    self.current_frame_face_position_list = []
                    self.current_frame_face_X_e_distance_list = []
                    self.current_frame_face_feature_list = []
                    self.reclassify_interval_cnt = 0

                    if self.current_frame_face_cnt == 0:
                        self.current_frame_face_name_list = []
                    else:
                        self.current_frame_face_name_list = []

                        # Get face encodings for all faces in frame
                        encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=face_locations)

                        for i, (top, right, bottom, left) in enumerate(face_locations):
                            x, y, w, h = left, top, right - left, bottom - top
                            self.current_frame_face_centroid_list.append([int(x + w / 2), int(y + h / 2)])
                            self.current_frame_face_position_list.append((x, int(y + h + h / 4)))

                            if i < len(encodings):
                                self.current_frame_face_feature_list.append(encodings[i])
                            else:
                                self.current_frame_face_feature_list.append(np.zeros(128, dtype=float))

                            self.current_frame_face_name_list.append("unknown")

                        # Compare with known faces
                        for k in range(len(face_locations)):
                            self.current_frame_face_X_e_distance_list = []

                            for i in range(len(self.face_features_known_list)):
                                if str(self.face_features_known_list[i][0]) != '0.0':
                                    e_dist = self.return_euclidean_distance(
                                        self.current_frame_face_feature_list[k],
                                        self.face_features_known_list[i])
                                    self.current_frame_face_X_e_distance_list.append(e_dist)
                                else:
                                    self.current_frame_face_X_e_distance_list.append(999999999)

                            if self.current_frame_face_X_e_distance_list:
                                min_dist = min(self.current_frame_face_X_e_distance_list)
                                similar_person_num = self.current_frame_face_X_e_distance_list.index(min_dist)

                                # Threshold for face_recognition 128D is ~0.6
                                if min_dist < 0.6:
                                    name = self.face_name_known_list[similar_person_num]
                                    self.current_frame_face_name_list[k] = name
                                    self.attendance(name)

                            top, right, bottom, left = face_locations[k]
                            x, y, w, h = left, top, right - left, bottom - top
                            label = self.current_frame_face_name_list[k]
                            color = (0, 255, 0) if label != "unknown" else (0, 0, 255)
                            cv2.rectangle(img_rd, (x, y), (x + w, y + h), color, 2)
                            cv2.putText(img_rd, label, (x, max(0, y - 10)),
                                        self.font, 0.8, color, 2, cv2.LINE_AA)

                        self.draw_note(img_rd)

                if kk == ord('q'):
                    break

                self.update_fps()
                cv2.namedWindow("camera", 1)
                cv2.imshow("camera", img_rd)

    def run(self):
        cap = cv2.VideoCapture(0)
        self.process(cap)
        cap.release()
        cv2.destroyAllWindows()


def main():
    logging.basicConfig(level=logging.INFO)
    Face_Recognizer_con = Face_Recognizer()
    Face_Recognizer_con.run()


if __name__ == '__main__':
    main()
