import csv
import ctypes
import sys
import numpy as np
import cv2
import time
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime

# Inisialisasi Kinect
kinect = PyKinectRuntime.PyKinectRuntime(
    PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Depth | PyKinectV2.FrameSourceTypes_Body)


class KalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(6, 3)
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], dtype=np.float32)
        # Parameter yang disesuaikan
        self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * 1e-2  # Naikkan noise proses
        self.kf.measurementNoiseCov = np.eye(3, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 1e-4
        self.kf.statePost = np.zeros((6, 1), dtype=np.float32)
        self.missing_counter = 0

    def update(self, measurement):
        try:
            prediction = self.kf.predict()
            if measurement is not None:
                # Pastikan measurement adalah NumPy array
                if not isinstance(measurement, np.ndarray):
                    measurement = np.array(measurement, dtype=np.float32)
                # Validasi measurement
                if np.any(np.isnan(measurement)) or np.any(np.isinf(measurement)):
                    return prediction[:3].flatten() * 0.8  # Dampening
                corrected = self.kf.correct(measurement)
                return corrected[:3].flatten()
            else:
                return prediction[:3].flatten() * 0.8  # Dampening tanpa measurement
        except cv2.error as e:
            print(f"OpenCV Error: {e}")
            return np.zeros(3)

# Inisialisasi Kalman Filter untuk setiap joint
kalman_filters = {i: KalmanFilter() for i in range(PyKinectV2.JointType_Count)}


def check_distance_limit(pos1, pos2, max_distance=0.5):
    return np.linalg.norm(np.array(pos1) - np.array(pos2)) <= max_distance


def draw_skeleton(frame, joints, joint_points):
    color_shoulder = (255, 0, 0)
    color_elbow = (0, 255, 0)
    color_wrist = (0, 0, 255)
    color_hip = (128, 0, 128)
    color_knee = (0, 255, 255)
    color_ankle = (255, 165, 0)
    color_spine = (75, 0, 130)
    color_hand_tip = (255, 105, 180)
    color_thumb = (139, 69, 19)

    bones = [
        (PyKinectV2.JointType_Head, PyKinectV2.JointType_Neck, color_spine),
        (PyKinectV2.JointType_Neck, PyKinectV2.JointType_SpineShoulder, color_spine),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_SpineMid, color_spine),
        (PyKinectV2.JointType_SpineMid, PyKinectV2.JointType_SpineBase, color_spine),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_ShoulderLeft, color_shoulder),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_ShoulderRight, color_shoulder),
        (PyKinectV2.JointType_ShoulderLeft, PyKinectV2.JointType_ElbowLeft, color_elbow),
        (PyKinectV2.JointType_ShoulderRight, PyKinectV2.JointType_ElbowRight, color_elbow),
        (PyKinectV2.JointType_ElbowLeft, PyKinectV2.JointType_WristLeft, color_wrist),
        (PyKinectV2.JointType_ElbowRight, PyKinectV2.JointType_WristRight, color_wrist),
        (PyKinectV2.JointType_SpineBase, PyKinectV2.JointType_HipLeft, color_hip),
        (PyKinectV2.JointType_SpineBase, PyKinectV2.JointType_HipRight, color_hip),
        (PyKinectV2.JointType_HipLeft, PyKinectV2.JointType_KneeLeft, color_knee),
        (PyKinectV2.JointType_HipRight, PyKinectV2.JointType_KneeRight, color_knee),
        (PyKinectV2.JointType_KneeLeft, PyKinectV2.JointType_AnkleLeft, color_ankle),
        (PyKinectV2.JointType_KneeRight, PyKinectV2.JointType_AnkleRight, color_ankle),
        (PyKinectV2.JointType_WristRight, PyKinectV2.JointType_HandRight, color_wrist),
        (PyKinectV2.JointType_HandRight, PyKinectV2.JointType_HandTipRight, color_hand_tip),
        (PyKinectV2.JointType_HandRight, PyKinectV2.JointType_ThumbRight, color_thumb),
        (PyKinectV2.JointType_WristLeft, PyKinectV2.JointType_HandLeft, color_wrist),
        (PyKinectV2.JointType_HandLeft, PyKinectV2.JointType_HandTipLeft, color_hand_tip),
        (PyKinectV2.JointType_HandLeft, PyKinectV2.JointType_ThumbLeft, color_thumb)
    ]

    for bone in bones:
        joint1, joint2, color = bone
        if joints[joint1].TrackingState == PyKinectV2.TrackingState_NotTracked:
            continue
        if joints[joint2].TrackingState == PyKinectV2.TrackingState_NotTracked:
            continue

        try:
            # Prioritaskan posisi Inferred dari Kinect
            if joints[joint1].TrackingState == PyKinectV2.TrackingState_Inferred:
                pos1 = [joints[joint1].Position.x, joints[joint1].Position.y, joints[joint1].Position.z]
            else:
                pos1 = kalman_filters[joint1].update(
                    [joints[joint1].Position.x, joints[joint1].Position.y, joints[joint1].Position.z]
                    if joints[joint1].TrackingState == PyKinectV2.TrackingState_Tracked else None)

            if joints[joint2].TrackingState == PyKinectV2.TrackingState_Inferred:
                pos2 = [joints[joint2].Position.x, joints[joint2].Position.y, joints[joint2].Position.z]
            else:
                pos2 = kalman_filters[joint2].update(
                    [joints[joint2].Position.x, joints[joint2].Position.y, joints[joint2].Position.z]
                    if joints[joint2].TrackingState == PyKinectV2.TrackingState_Tracked else None)

            # Validasi posisi
            if pos1 is None or pos2 is None:
                continue
            if not check_distance_limit(pos1, pos2, max_distance=0.6):
                continue

            # Konversi ke depth space
            joint1_depth = kinect._mapper.MapCameraPointToDepthSpace(PyKinectV2._CameraSpacePoint(*pos1))
            joint2_depth = kinect._mapper.MapCameraPointToDepthSpace(PyKinectV2._CameraSpacePoint(*pos2))

            if not (np.isfinite(joint1_depth.x) and np.isfinite(joint1_depth.y) and
                    np.isfinite(joint2_depth.x) and np.isfinite(joint2_depth.y)):
                continue

            cv2.line(frame,
                     (int(round(joint1_depth.x)), int(round(joint1_depth.y))),
                     (int(round(joint2_depth.x)), int(round(joint2_depth.y))),
                     color, 5)
        except Exception as e:
            print(f"Error: {e}")
            continue


def convert_to_relative_positions(joints, joint_initial_detection):
    spine_base = joints[PyKinectV2.JointType_SpineBase].Position
    joint_positions = []

    for joint in range(PyKinectV2.JointType_Count):
        if joints[joint].TrackingState == PyKinectV2.TrackingState_Tracked:
            pos = [joints[joint].Position.x, joints[joint].Position.y, joints[joint].Position.z]
            joint_initial_detection[joint] = True
        elif joints[joint].TrackingState == PyKinectV2.TrackingState_Inferred:
            pos = [joints[joint].Position.x, joints[joint].Position.y, joints[joint].Position.z]
        else:
            if joint_initial_detection[joint]:
                pos = kalman_filters[joint].update(None)
                if pos is None:
                    pos = [0, 0, 0]
            else:
                pos = [0, 0, 0]

        # Batasi jarak maksimum dari SpineBase
        if np.linalg.norm(np.array(pos) - np.array([spine_base.x, spine_base.y, spine_base.z])) > 1.2:
            pos = [0, 0, 0]

        # Konversi ke posisi relatif
        if joint == PyKinectV2.JointType_SpineBase:
            relative_pos = [0.0, 0.0, 0.0]
        else:
            relative_pos = [
                round(pos[0] - spine_base.x, 3),
                round(pos[1] - spine_base.y, 3),
                round(pos[2] - spine_base.z, 3)
            ]
        joint_positions.append(relative_pos)
    return joint_positions


# Fungsi untuk menghitung sudut antara dua vektor
def calculate_angle(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    cos_theta = np.dot(a, b) / (norm_a * norm_b)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle = np.arccos(cos_theta)
    return np.degrees(angle)


def calculate_plane_angles(vec1, vec2):
    # XY plane
    vec1_xy = vec1.copy()
    vec1_xy[2] = 0
    vec2_xy = vec2.copy()
    vec2_xy[2] = 0
    xy = round(calculate_angle(vec1_xy, vec2_xy), 3)

    # YZ plane
    vec1_yz = vec1.copy()
    vec1_yz[0] = 0
    vec2_yz = vec2.copy()
    vec2_yz[0] = 0
    yz = round(calculate_angle(vec1_yz, vec2_yz), 3)

    # XZ plane
    vec1_xz = vec1.copy()
    vec1_xz[1] = 0
    vec2_xz = vec2.copy()
    vec2_xz[1] = 0
    xz = round(calculate_angle(vec1_xz, vec2_xz), 3)

    return xy, yz, xz


def calculate_joint_angles(joints):
    right_shoulder = np.array([joints[PyKinectV2.JointType_ShoulderRight].Position.x,
                               joints[PyKinectV2.JointType_ShoulderRight].Position.y,
                               joints[PyKinectV2.JointType_ShoulderRight].Position.z])
    right_elbow = np.array([joints[PyKinectV2.JointType_ElbowRight].Position.x,
                            joints[PyKinectV2.JointType_ElbowRight].Position.y,
                            joints[PyKinectV2.JointType_ElbowRight].Position.z])
    right_wrist = np.array([joints[PyKinectV2.JointType_WristRight].Position.x,
                            joints[PyKinectV2.JointType_WristRight].Position.y,
                            joints[PyKinectV2.JointType_WristRight].Position.z])
    left_shoulder = np.array([joints[PyKinectV2.JointType_ShoulderLeft].Position.x,
                              joints[PyKinectV2.JointType_ShoulderLeft].Position.y,
                              joints[PyKinectV2.JointType_ShoulderLeft].Position.z])
    left_elbow = np.array([joints[PyKinectV2.JointType_ElbowLeft].Position.x,
                           joints[PyKinectV2.JointType_ElbowLeft].Position.y,
                           joints[PyKinectV2.JointType_ElbowLeft].Position.z])
    left_wrist = np.array([joints[PyKinectV2.JointType_WristLeft].Position.x,
                           joints[PyKinectV2.JointType_WristLeft].Position.y,
                           joints[PyKinectV2.JointType_WristLeft].Position.z])
    right_hip = np.array([joints[PyKinectV2.JointType_HipRight].Position.x,
                          joints[PyKinectV2.JointType_HipRight].Position.y,
                          joints[PyKinectV2.JointType_HipRight].Position.z])
    right_knee = np.array([joints[PyKinectV2.JointType_KneeRight].Position.x,
                           joints[PyKinectV2.JointType_KneeRight].Position.y,
                           joints[PyKinectV2.JointType_KneeRight].Position.z])
    right_ankle = np.array([joints[PyKinectV2.JointType_AnkleRight].Position.x,
                            joints[PyKinectV2.JointType_AnkleRight].Position.y,
                            joints[PyKinectV2.JointType_AnkleRight].Position.z])
    left_hip = np.array([joints[PyKinectV2.JointType_HipLeft].Position.x,
                         joints[PyKinectV2.JointType_HipLeft].Position.y,
                         joints[PyKinectV2.JointType_HipLeft].Position.z])
    left_knee = np.array([joints[PyKinectV2.JointType_KneeLeft].Position.x,
                          joints[PyKinectV2.JointType_KneeLeft].Position.y,
                          joints[PyKinectV2.JointType_KneeLeft].Position.z])
    left_ankle = np.array([joints[PyKinectV2.JointType_AnkleLeft].Position.x,
                           joints[PyKinectV2.JointType_AnkleLeft].Position.y,
                           joints[PyKinectV2.JointType_AnkleLeft].Position.z])
    spine_shoulder = np.array([joints[PyKinectV2.JointType_SpineShoulder].Position.x,
                               joints[PyKinectV2.JointType_SpineShoulder].Position.y,
                               joints[PyKinectV2.JointType_SpineShoulder].Position.z])
    spine_base = np.array([joints[PyKinectV2.JointType_SpineBase].Position.x,
                           joints[PyKinectV2.JointType_SpineBase].Position.y,
                           joints[PyKinectV2.JointType_SpineBase].Position.z])

    # Right Shoulder
    rs_xy, rs_yz, rs_xz = calculate_plane_angles(spine_shoulder - right_shoulder,
                                                 right_elbow - right_shoulder)
    # Left Shoulder
    ls_xy, ls_yz, ls_xz = calculate_plane_angles(spine_shoulder - left_shoulder,
                                                 left_elbow - left_shoulder)
    # Right Elbow
    re_xy, re_yz, re_xz = calculate_plane_angles(right_shoulder - right_elbow,
                                                 right_wrist - right_elbow)
    # Left Elbow
    le_xy, le_yz, le_xz = calculate_plane_angles(left_shoulder - left_elbow,
                                                 left_wrist - left_elbow)
    # Right Hip
    rh_xy, rh_yz, rh_xz = calculate_plane_angles(spine_base - right_hip,
                                                 right_knee - right_hip)
    # Left Hip
    lh_xy, lh_yz, lh_xz = calculate_plane_angles(spine_base - left_hip,
                                                 left_knee - left_hip)
    # Right Knee
    rk_xy, rk_yz, rk_xz = calculate_plane_angles(right_hip - right_knee,
                                                 right_ankle - right_knee)
    # Left Knee
    lk_xy, lk_yz, lk_xz = calculate_plane_angles(left_hip - left_knee,
                                                 left_ankle - left_knee)

    return [
        rs_xy, rs_yz, rs_xz,
        ls_xy, ls_yz, ls_xz,
        re_xy, re_yz, re_xz,
        le_xy, le_yz, le_xz,
        rh_xy, rh_yz, rh_xz,
        lh_xy, lh_yz, lh_xz,
        rk_xy, rk_yz, rk_xz,
        lk_xy, lk_yz, lk_xz
    ]

def buffer_skeleton_data(joints, frame_buffer):
    joint_positions = convert_to_relative_positions(joints)
    joint_angles = calculate_joint_angles(joints)
    frame_data = np.array(joint_positions).flatten().tolist() + joint_angles
    frame_buffer.append(frame_data)
    return len(frame_buffer) == 5  # Buffer penuh setelah 5 frame


def main():
    frame_buffer = []
    label = "1"
    instance_count = 0  # Untuk melacak jumlah instance yang disimpan

    # Inisialisasi status awal untuk setiap joint
    joint_initial_detection = {joint: False for joint in range(PyKinectV2.JointType_Count)}

    with open('p/Melambai/Riqi11.csv', mode='w', newline='') as file:
        csv_writer = csv.writer(file)

        # Menulis header CSV
        header = ['Label']
        angle_names = ['R_Shoulder', 'L_Shoulder', 'R_Elbow', 'L_Elbow',
                       'R_Hip', 'L_Hip', 'R_Knee', 'L_Knee']
        plane_suffixes = ['_XY', '_YZ', '_XZ']
        for frame in range(5):
            for joint in range(PyKinectV2.JointType_Count):
                header += [f'Frame{frame + 1}_Joint_{joint}_X',
                           f'Frame{frame + 1}_Joint_{joint}_Y',
                           f'Frame{frame + 1}_Joint_{joint}_Z']
            for name in angle_names:
                for suffix in plane_suffixes:
                    header.append(f'Frame{frame + 1}_{name}_Angle{suffix}')
        csv_writer.writerow(header)

        recording_started = False  # Flag untuk menandai apakah perekaman sudah dimulai
        countdown_start_time = None  # Waktu mulai countdown

        while True:
            # Cek apakah program harus berhenti setelah mendapatkan 30 instance data
            if instance_count >= 30:
                print("Telah menyimpan 50 instance data, program berhenti.")
                break

            # Cek jika ada frame depth baru
            if kinect.has_new_depth_frame():
                depth_frame = kinect.get_last_depth_frame()
                depth_image = depth_frame.reshape((424, 512)).astype(np.uint16)
                depth_image_normalized = np.uint8(depth_image / np.max(depth_image) * 255)
                depth_image_bgr = cv2.cvtColor(depth_image_normalized, cv2.COLOR_GRAY2BGR)

                # Jika ada body frame baru
                if kinect.has_new_body_frame():
                    color_frame = kinect.get_last_color_frame()
                    color_image = color_frame.reshape((1080, 1920, 4)).astype(np.uint8)
                    color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGRA2BGR)

                    # Resize agar mendekati ukuran depth frame, tetap proporsional
                    scale_factor = 0.39
                    color_image_resized = cv2.resize(color_image_rgb, (0, 0), fx=scale_factor, fy=scale_factor)

                    bodies = kinect.get_last_body_frame()
                    skeleton_detected = False

                    if bodies is not None:
                        for i in range(0, kinect.max_body_count):
                            body = bodies.bodies[i]
                            if body.is_tracked:
                                skeleton_detected = True
                                joints = body.joints
                                joint_points = {}

                                # Jika skeleton terdeteksi dan belum mulai merekam
                                if not recording_started:
                                    print("Skeleton terdeteksi! Perekaman akan dimulai dalam 5 detik...")
                                    countdown_start_time = time.time()  # Catat waktu mulai countdown
                                    recording_started = True  # Aktifkan flag perekaman

                                # Jika sudah melewati countdown 5 detik, mulai merekam
                                if recording_started and (time.time() - countdown_start_time >= 3):
                                    # Proses normalisasi dan perhitungan sudut
                                    joint_positions = convert_to_relative_positions(joints, joint_initial_detection)
                                    joint_angles = calculate_joint_angles(joints)

                                    # Simpan data skeleton
                                    frame_data = np.array(joint_positions).flatten().tolist() + joint_angles
                                    frame_buffer.append(frame_data)
                                    if len(frame_buffer) == 5:
                                        data_with_label = [label] + np.array(frame_buffer).flatten().tolist()
                                        csv_writer.writerow(data_with_label)
                                        frame_buffer.clear()
                                        instance_count += 1
                                        print(f"Instance {instance_count} disimpan.")

                                # Visualisasi skeleton
                                draw_skeleton(depth_image_bgr, joints, joint_points)
                                break

                    # Tampilkan RGB image
                    cv2.imshow('RGB Camera', color_image_resized)

                # Tampilkan frame depth dengan skeleton
                cv2.imshow('Depth with Skeleton', depth_image_bgr)

            # Keluar jika 'q' ditekan
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    kinect.close()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()

