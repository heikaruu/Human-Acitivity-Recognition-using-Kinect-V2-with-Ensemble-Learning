import joblib
import torch
import numpy as np
from datetime import datetime
import csv
from concurrent.futures import ThreadPoolExecutor
from ann_model import ANNModel  # Class ANNModel dipindah ke ann_model.py
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime
import cv2
import time
from collections import Counter
import threading

Prediction_lock = threading.Lock()
# Inisialisasi Kinect
kinect = PyKinectRuntime.PyKinectRuntime(
    PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Depth | PyKinectV2.FrameSourceTypes_Body)


def draw_skeleton(frame, joints, joint_points, body_id):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    color = colors[hash(body_id) % len(colors)]

    bones = [
        (PyKinectV2.JointType_Head, PyKinectV2.JointType_Neck),
        (PyKinectV2.JointType_Neck, PyKinectV2.JointType_SpineShoulder),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_SpineMid),
        (PyKinectV2.JointType_SpineMid, PyKinectV2.JointType_SpineBase),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_ShoulderLeft),
        (PyKinectV2.JointType_SpineShoulder, PyKinectV2.JointType_ShoulderRight),
        (PyKinectV2.JointType_ShoulderLeft, PyKinectV2.JointType_ElbowLeft),
        (PyKinectV2.JointType_ShoulderRight, PyKinectV2.JointType_ElbowRight),
        (PyKinectV2.JointType_ElbowLeft, PyKinectV2.JointType_WristLeft),
        (PyKinectV2.JointType_ElbowRight, PyKinectV2.JointType_WristRight),
        (PyKinectV2.JointType_SpineBase, PyKinectV2.JointType_HipLeft),
        (PyKinectV2.JointType_SpineBase, PyKinectV2.JointType_HipRight),
        (PyKinectV2.JointType_HipLeft, PyKinectV2.JointType_KneeLeft),
        (PyKinectV2.JointType_HipRight, PyKinectV2.JointType_KneeRight),
        (PyKinectV2.JointType_KneeLeft, PyKinectV2.JointType_AnkleLeft),
        (PyKinectV2.JointType_KneeRight, PyKinectV2.JointType_AnkleRight),
        (PyKinectV2.JointType_WristRight, PyKinectV2.JointType_HandRight),
        (PyKinectV2.JointType_HandRight, PyKinectV2.JointType_HandTipRight),
        (PyKinectV2.JointType_HandRight, PyKinectV2.JointType_ThumbRight),
        (PyKinectV2.JointType_WristLeft, PyKinectV2.JointType_HandLeft),
        (PyKinectV2.JointType_HandLeft, PyKinectV2.JointType_HandTipLeft),
        (PyKinectV2.JointType_HandLeft, PyKinectV2.JointType_ThumbLeft),
        (PyKinectV2.JointType_AnkleLeft, PyKinectV2.JointType_FootLeft),
        (PyKinectV2.JointType_AnkleRight, PyKinectV2.JointType_FootRight)
    ]
    for joint1, joint2 in bones:
        if joint1 in joint_points and joint2 in joint_points:
            pt1 = joint_points[joint1]
            pt2 = joint_points[joint2]
            cv2.line(frame, pt1, pt2, color, 2)
        if joints[joint1].TrackingState == PyKinectV2.TrackingState_NotTracked:
            continue
        if joints[joint2].TrackingState == PyKinectV2.TrackingState_NotTracked:
            continue
        # Ambil posisi langsung dari Kinect
        pos1 = [joints[joint1].Position.x, joints[joint1].Position.y, joints[joint1].Position.z]
        pos2 = [joints[joint2].Position.x, joints[joint2].Position.y, joints[joint2].Position.z]

        # Konversi ke depth space
        joint1_depth = kinect._mapper.MapCameraPointToDepthSpace(PyKinectV2._CameraSpacePoint(*pos1))
        joint2_depth = kinect._mapper.MapCameraPointToDepthSpace(PyKinectV2._CameraSpacePoint(*pos2))

        if not (np.isfinite(joint1_depth.x) and np.isfinite(joint1_depth.y) and
                np.isfinite(joint2_depth.x) and np.isfinite(joint2_depth.y)):
            continue

        cv2.line(frame,
                 (int(round(joint1_depth.x)), int(round(joint1_depth.y))),
                 (int(round(joint2_depth.x)), int(round(joint2_depth.y))),
                 color, 3)
    pass

def extract_relative_positions(joints, body_id):
    start = time.perf_counter()
    print("[LOG] Memulai ekstraksi posisi relatif")
    spine_base = joints[PyKinectV2.JointType_SpineBase].Position
    joint_positions = []
    for joint in range(PyKinectV2.JointType_Count):
        if joints[joint].TrackingState == PyKinectV2.TrackingState_NotTracked:
            relative_pos = [0.0, 0.0, 0.0]
        else:
            pos = [joints[joint].Position.x, joints[joint].Position.y, joints[joint].Position.z]
            relative_pos = [
                round(pos[0] - spine_base.x, 3),
                round(pos[1] - spine_base.y, 3),
                round(pos[2] - spine_base.z, 3)
            ]
        joint_positions.append(relative_pos)
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai ekstraksi posisi relatif (waktu: {elapsed:.4f}s)")
    return joint_positions
    pass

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


def extract_joint_angles(joints, body_id):
    """Hitung sudut sendi dalam 3 bidang (XY, YZ, XZ)."""
    start = time.perf_counter()
    print("[LOG] Memulai ekstraksi sudut sendi")
    # Ambil posisi sendi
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

    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai ekstraksi sudut sendi (waktu: {elapsed:.4f}s)")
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
    pass

# Load model
svm_model = joblib.load("Anew/polynomial_best_model.pkl")
dt_model = joblib.load("Anew/entropy_np.pkl")
ann_model = ANNModel(input_size=495, hidden_size=64, output_size=5)
ann_model.load_state_dict(torch.load("Anew/ReLU.pth"))
ann_model.eval()

# Load scaler dan imputer
scaler_ann = joblib.load("Anew/scaler.pkl")
scaler_dt = joblib.load("Anew/scaler_dt.pkl")
imputer_dt = joblib.load("Anew/imputer_dt.pkl")

# Label
activity_labels = {
    0: "Duduk",
    1: "Berdiri",
    2: "Berjalan",
    3: "Membawa",
    4: "Melambai"
}

global_predictions = {
    "ANN": "Unknown",
    "SVM": "Unknown",
    "DTree": "Unknown"
}


# # Prediksi ANN
# def predict_ann(buffer):
#     input_data = np.concatenate(buffer).reshape(1, -1)
#     scaled = scaler_ann.transform(input_data)
#     tensor = torch.tensor(scaled, dtype=torch.float32)
#     with torch.no_grad():
#         output = ann_model(tensor)
#         label = torch.argmax(output, dim=1).item()
#     return activity_labels.get(label, "Unknown")
#
# # Prediksi SVM
# def predict_svm(buffer):
#     input_data = np.array(buffer).reshape(1, -1)
#     label = svm_model.predict(input_data)[0]
#     return activity_labels.get(int(label), "Unknown")
#
# # Prediksi DTree
# def predict_dtree(buffer):
#     input_data = np.array(buffer).reshape(1, -1)
#     input_data = imputer_dt.transform(input_data)
#     input_data = scaler_dt.transform(input_data)
#     label = dt_model.predict(input_data)[0]
#     return activity_labels.get(int(label), "Unknown")

def predict_ann_with_confidence(buffer):
    start = time.perf_counter()
    print("[LOG] Memulai prediksi ANN")
    input_data = np.concatenate(buffer).reshape(1, -1)
    scaled = scaler_ann.transform(input_data)
    tensor = torch.tensor(scaled, dtype=torch.float32)
    with torch.no_grad():
        output = ann_model(tensor)
        proba = output.cpu().numpy().flatten()
        label = np.argmax(proba)
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai prediksi ANN (waktu: {elapsed:.4f}s)")
    return label, proba


def predict_svm_with_confidence(buffer):
    start = time.perf_counter()
    print("[LOG] Memulai prediksi SVM")
    input_data = np.array(buffer).reshape(1, -1)
    proba = svm_model.predict_proba(input_data)[0]
    label = np.argmax(proba)
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai prediksi SVM (waktu: {elapsed:.4f}s)")
    return label, proba


def predict_dtree_with_confidence(buffer):
    start = time.perf_counter()
    print("[LOG] Memulai prediksi DTree")
    input_data = np.array(buffer).reshape(1, -1)
    input_data = imputer_dt.transform(input_data)
    input_data = scaler_dt.transform(input_data)
    proba = dt_model.predict_proba(input_data)[0]
    label = np.argmax(proba)
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai prediksi DTree (waktu: {elapsed:.4f}s)")
    return label, proba


def hard_voting(pred_svm, pred_dtree, pred_ann):
    start = time.perf_counter()
    print("[LOG] Melakukan hard voting")
    votes = [pred_svm, pred_dtree, pred_ann]
    vote_counts = Counter(votes)
    top_votes = vote_counts.most_common()
    result = "False" if top_votes[0][1] == 1 else top_votes[0][0]
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai hard voting (waktu: {elapsed:.4f}s)")
    return result


def soft_voting(svm_proba, dtree_proba, ann_proba):
    start = time.perf_counter()
    print("[LOG] Melakukan soft voting")
    all_proba = np.array([svm_proba, dtree_proba, ann_proba])
    mean_proba = np.mean(all_proba, axis=0)
    result = np.argmax(mean_proba)
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai soft voting (waktu: {elapsed:.4f}s)")
    return result


def weighted_voting(svm_label, dtree_label, ann_label):
    start = time.perf_counter()
    print("[LOG] Melakukan weighted voting")
    weights = {svm_label: 0.966, ann_label: 0.990, dtree_label: 0.963}
    weighted_counts = {}
    for label in [svm_label, ann_label, dtree_label]:
        weighted_counts[label] = weighted_counts.get(label, 0) + weights.get(label, 0)
    result = max(weighted_counts.items(), key=lambda x: x[1])[0]
    elapsed = time.perf_counter() - start
    print(f"[LOG] Selesai weighted voting (waktu: {elapsed:.4f}s)")
    return result


# Jalankan semua prediksi secara paralel
def run_parallel_predictions(buffer, frame_count, csv_filename, frame_process_start, body_id):
    total_start = time.perf_counter()
    print(f"[LOG] Frame {frame_count}: Mulai proses prediksi paralel untuk body {body_id}")

    # Jalankan prediksi
    with ThreadPoolExecutor() as executor:
        future_ann = executor.submit(predict_ann_with_confidence, buffer)
        future_svm = executor.submit(predict_svm_with_confidence, buffer)
        future_dtree = executor.submit(predict_dtree_with_confidence, buffer)
        ann_label, ann_proba = future_ann.result()
        svm_label, svm_proba = future_svm.result()
        dtree_label, dtree_proba = future_dtree.result()

        # Voting
        future_hard = executor.submit(hard_voting, svm_label, dtree_label, ann_label)
        future_soft = executor.submit(soft_voting, svm_proba, dtree_proba, ann_proba)
        future_weighted = executor.submit(weighted_voting, svm_label, dtree_label, ann_label)
        hard_vote_num = future_hard.result()
        soft_vote_num = future_soft.result()
        weighted_vote_num = future_weighted.result()

    # Konversi label
    hard_vote = activity_labels.get(hard_vote_num, "Unknown")
    soft_vote = activity_labels.get(soft_vote_num, "Unknown")
    weighted_vote = activity_labels.get(weighted_vote_num, "Unknown")

    # Simpan prediksi per-tubuh
    global global_predictions
    global_predictions[body_id] = {
        "ANN": activity_labels[ann_label],
        "SVM": activity_labels[svm_label],
        "DTree": activity_labels[dtree_label],
        "Hard Voting": hard_vote,
        "Soft Voting": soft_vote,
        "Weighted Voting": weighted_vote
    }

    total_frame_process_time = time.perf_counter() - frame_process_start
    print(f"[LOG] Frame {frame_count}: Total waktu prediksi untuk body {body_id}: {total_frame_process_time:.4f}s")


def draw_predictions_on_frame(frame, tracked_bodies):
    font = cv2.FONT_HERSHEY_SIMPLEX
    colors = {
        "ANN": (255, 0, 0),  # Biru
        "SVM": (0, 255, 0),  # Hijau
        "DTree": (0, 0, 255),  # Merah
        "Voting": (0, 255, 255)  # Kuning
    }

    # Gambar prediksi di atas kepala setiap tubuh
    for idx, body in enumerate(tracked_bodies):
        body_id = idx  # gunakan indeks sebagai ID
        if body_id not in global_predictions:
            continue

        # Ambil posisi kepala
        joints = body.joints
        head_joint = joints[PyKinectV2.JointType_Head]
        if head_joint.TrackingState == PyKinectV2.TrackingState_NotTracked:
            continue

        head_pos = [head_joint.Position.x, head_joint.Position.y, head_joint.Position.z]
        head_depth_point = kinect._mapper.MapCameraPointToDepthSpace(
            PyKinectV2._CameraSpacePoint(*head_pos)
        )

        if np.isfinite(head_depth_point.x) and np.isfinite(head_depth_point.y):
            head_x = int(head_depth_point.x)
            head_y = int(head_depth_point.y - 40)
            soft_vote_label = global_predictions[body_id].get("Soft Voting", "Unknown")
            cv2.putText(frame, soft_vote_label, (head_x, head_y),
                        font, 1.2, colors["Voting"], 2, cv2.LINE_AA)

def main():
    # Variabel utama
    MAX_DURATION = 1000000
    global_predictions = {}
    previous_time = None
    last_depth_frame = None
    start_time = None
    frame_count = 0
    body_buffers = {}

    while True:
        if kinect.has_new_depth_frame():
            # Ambil frame depth
            depth_frame = kinect.get_last_depth_frame()
            if last_depth_frame is not None and np.array_equal(depth_frame, last_depth_frame):
                continue  # Hindari duplikasi frame
            last_depth_frame = depth_frame.copy()

            # Hitung FPS
            current_time = time.perf_counter()
            if previous_time is not None:
                delta_time = current_time - previous_time
                fps = 1 / delta_time if delta_time > 0 else 0
            previous_time = current_time

            # Normalisasi dan konversi depth frame
            depth_image = depth_frame.reshape((424, 512)).astype(np.uint16)
            depth_image_normalized = np.uint8(depth_image / np.max(depth_image) * 255)
            depth_image_bgr = cv2.cvtColor(depth_image_normalized, cv2.COLOR_GRAY2BGR)

            # Ambil frame warna (untuk tampilan)
            if kinect.has_new_color_frame():
                color_frame = kinect.get_last_color_frame()
                color_image = color_frame.reshape((1080, 1920, 4)).astype(np.uint8)
                color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGRA2BGR)
                color_image_resized = cv2.resize(color_image_rgb, (0, 0), fx=0.39, fy=0.39)

            # Ambil frame tubuh
            if kinect.has_new_body_frame():
                bodies = kinect.get_last_body_frame()
                tracked_bodies = []

                # Deteksi semua tubuh terlacak
                if bodies is not None:
                    tracked_bodies = [body for body in bodies.bodies if body.is_tracked]
                    # Di dalam loop pemrosesan tubuh
                    for body_index, body in enumerate(tracked_bodies):
                        body_id = body_index
                        if body_id not in body_buffers:
                            body_buffers[body_id] = {"buffer": [], "joints": []}

                        # Simpan joints dan konversi ke depth space
                        joints = body.joints
                        joint_points = body_buffers[body_id].get("joint_points", {})

                        for joint_type in range(PyKinectV2.JointType_Count):
                            joint = joints[joint_type]
                            if joint.TrackingState == PyKinectV2.TrackingState_NotTracked:
                                continue

                            pos = [joint.Position.x, joint.Position.y, joint.Position.z]
                            depth_point = kinect._mapper.MapCameraPointToDepthSpace(
                                PyKinectV2._CameraSpacePoint(*pos)
                            )

                            if np.isfinite(depth_point.x) and np.isfinite(depth_point.y):
                                joint_points[joint_type] = (int(depth_point.x), int(depth_point.y))

                        # Simpan joint_points untuk digunakan di draw_skeleton
                        body_buffers[body_id]["joint_points"] = joint_points

                        # Ekstraksi fitur
                        joints = body.joints
                        with ThreadPoolExecutor() as executor:
                            future_positions = executor.submit(extract_relative_positions, joints, body_id)
                            future_angles = executor.submit(extract_joint_angles, joints, body_id)
                            joint_positions = future_positions.result()
                            joint_angles = future_angles.result()

                        # Buat data frame
                        frame_data = np.array(joint_positions).flatten().tolist() + joint_angles
                        body_buffers[body_id]["buffer"].append(frame_data)

                        # Tambah frame_count
                        frame_count += 1  # ← Baris ini harus aktif

                        # Prediksi jika buffer penuh
                        if len(body_buffers[body_id]["buffer"]) >= 5:
                            buffer = body_buffers[body_id]["buffer"][-5:]
                            frame_process_start = time.perf_counter()  #
                            run_parallel_predictions(buffer, frame_count, None, frame_process_start, body_id)

                        # Gambar skeleton
                        draw_skeleton(depth_image_bgr, joints, joint_points, body_id)
                # Tampilkan prediksi
                draw_predictions_on_frame(depth_image_bgr, tracked_bodies)

                # Tampilkan frame warna
                if 'color_image_resized' in locals():
                    cv2.imshow('RGB Camera', color_image_resized)

            # Tampilkan frame depth
            cv2.imshow('Depth with Skeleton', depth_image_bgr)

        # Keluar dengan tombol 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Tutup perangkat dan jendela
    kinect.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()