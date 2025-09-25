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

# Inisialisasi Kinect
kinect = PyKinectRuntime.PyKinectRuntime(
    PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Depth | PyKinectV2.FrameSourceTypes_Body)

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
        (PyKinectV2.JointType_HandLeft, PyKinectV2.JointType_ThumbLeft, color_thumb),
        (PyKinectV2.JointType_AnkleLeft, PyKinectV2.JointType_FootLeft, color_ankle),
        (PyKinectV2.JointType_AnkleRight, PyKinectV2.JointType_FootRight, color_ankle)
    ]
    for bone in bones:
        joint1, joint2, color = bone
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

def extract_relative_positions(joints):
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
    return joint_positions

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

def extract_joint_angles(joints):
    """Hitung sudut sendi dalam 3 bidang (XY, YZ, XZ)."""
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
    input_data = np.concatenate(buffer).reshape(1, -1)
    scaled = scaler_ann.transform(input_data)
    tensor = torch.tensor(scaled, dtype=torch.float32)
    with torch.no_grad():
        output = ann_model(tensor)
        proba = output.cpu().numpy().flatten()
        label = np.argmax(proba)
    return label, proba

def predict_svm_with_confidence(buffer):
    input_data = np.array(buffer).reshape(1, -1)
    proba = svm_model.predict_proba(input_data)[0]
    label = np.argmax(proba)
    return label, proba

def predict_dtree_with_confidence(buffer):
    input_data = np.array(buffer).reshape(1, -1)
    input_data = imputer_dt.transform(input_data)
    input_data = scaler_dt.transform(input_data)
    proba = dt_model.predict_proba(input_data)[0]
    label = np.argmax(proba)
    return label, proba

def hard_voting(pred_svm, pred_dtree, pred_ann):
    votes = [pred_svm, pred_dtree, pred_ann]
    vote_counts = Counter(votes)
    top_votes = vote_counts.most_common()
    if top_votes[0][1] == 1:
        return "False"
    else:
        return top_votes[0][0]  # Kembalikan label numerik

def soft_voting(svm_proba, dtree_proba, ann_proba):
    all_proba = np.array([svm_proba, dtree_proba, ann_proba])
    mean_proba = np.mean(all_proba, axis=0)
    return np.argmax(mean_proba)  # Kembalikan label numerik

def weighted_voting(svm_label, dtree_label, ann_label):
    weights = {
        svm_label: 0.966,
        ann_label: 0.990,
        dtree_label: 0.963
    }
    weighted_counts = {}
    for label in [svm_label, ann_label, dtree_label]:
        weighted_counts[label] = weighted_counts.get(label, 0) + weights.get(label, 0)
    weighted_hard_vote = max(weighted_counts.items(), key=lambda x: x[1])[0]
    return weighted_hard_vote  # Kembalikan label numerik


# Jalankan semua prediksi secara paralel
def run_parallel_predictions(buffer, frame_count, csv_filename):
    global global_predictions
    with ThreadPoolExecutor() as executor:
        # Prediksi model
        future_ann = executor.submit(predict_ann_with_confidence, buffer)
        future_svm = executor.submit(predict_svm_with_confidence, buffer)
        future_dtree = executor.submit(predict_dtree_with_confidence, buffer)

        # Tunggu hasil prediksi
        ann_label, ann_proba = future_ann.result()
        svm_label, svm_proba = future_svm.result()
        dtree_label, dtree_proba = future_dtree.result()

        # Kirim tugas voting ke thread pool
        future_hard = executor.submit(hard_voting, svm_label, dtree_label, ann_label)
        future_soft = executor.submit(soft_voting, svm_proba, dtree_proba, ann_proba)
        future_weighted = executor.submit(weighted_voting, svm_label, dtree_label, ann_label)

        # Tunggu hasil voting
        hard_vote_num = future_hard.result()
        soft_vote_num = future_soft.result()
        weighted_vote_num = future_weighted.result()

        # Konversi label numerik ke string
        hard_vote = activity_labels.get(hard_vote_num, "Unknown")
        soft_vote = activity_labels.get(soft_vote_num, "Unknown")
        weighted_vote = activity_labels.get(weighted_vote_num, "Unknown")

    # Simpan hasil ke global_predictions dan CSV
    global_predictions = {
        "ANN": activity_labels[ann_label],
        "SVM": activity_labels[svm_label],
        "DTree": activity_labels[dtree_label],
        "Hard Voting": hard_vote,
        "Soft Voting": soft_vote,
        "Weighted Voting": weighted_vote,
        "ANN_Proba": ann_proba,
        "SVM_Proba": svm_proba,
        "DTree_Proba": dtree_proba
    }

    # Simpan ke CSV
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"[Frame {frame_count}] ANN: {activity_labels[ann_label]} | SVM: {activity_labels[svm_label]} | DTree: {activity_labels[dtree_label]} | Hard: {hard_vote} | Soft: {soft_vote} | Weighted: {weighted_vote}")
    with open(csv_filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            frame_count, timestamp,
            activity_labels[ann_label], activity_labels[svm_label], activity_labels[dtree_label],
            hard_vote, soft_vote, weighted_vote
        ])


def draw_predictions_on_frame(frame, joints):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 2
    x = 10
    y_start = 30
    y_step = 30

    # Warna setiap model
    colors = {
        "ANN": (255, 0, 0),      # Biru
        "SVM": (0, 255, 0),      # Hijau
        "DTree": (0, 0, 255),    # Merah
        "Voting": (0, 255, 255)  # Kuning
    }

    # Tampilkan prediksi ANN, SVM, dan DTree di kiri atas
    for idx, model in enumerate(["ANN", "SVM", "DTree"]):
        prediction = global_predictions.get(model, "Unknown")
        text = f"{model}: {prediction}"
        y = y_start + idx * y_step
        cv2.putText(frame, text, (x, y), font, scale, colors.get(model, (255, 255, 255)), thickness, cv2.LINE_AA)

    # Ambil label voting dari global_predictions
    hard_vote_label = global_predictions.get("Hard Voting", "Unknown")
    soft_vote_label = global_predictions.get("Soft Voting", "Unknown")
    weighted_vote_label = global_predictions.get("Weighted Voting", "Unknown")

    # Tampilkan hasil voting tanpa confidence dan bobot
    voting_texts = [
        f"Hard: {hard_vote_label}",
        f"Soft: {soft_vote_label}",
        f"Weighted: {weighted_vote_label}"
    ]

    for idx, text in enumerate(voting_texts):
        y = y_start + (idx + 3) * y_step
        cv2.putText(frame, text, (x, y), font, scale, colors["Voting"], thickness, cv2.LINE_AA)

    # # Tampilkan hasil voting di atas kepala (gunakan Soft Voting saja)
    # if joints is not None:
    #     head_joint = joints[PyKinectV2.JointType_Head]
    #     if head_joint.TrackingState != PyKinectV2.TrackingState_NotTracked:
    #         head_pos = [head_joint.Position.x, head_joint.Position.y, head_joint.Position.z]
    #         # Konversi ke depth space
    #         head_depth_point = kinect._mapper.MapCameraPointToDepthSpace(
    #             PyKinectV2._CameraSpacePoint(*head_pos)
    #         )
    #         if np.isfinite(head_depth_point.x) and np.isfinite(head_depth_point.y):
    #             head_x = int(head_depth_point.x)
    #             head_y = int(head_depth_point.y - 40)
    #             cv2.putText(frame, soft_vote_label, (head_x, head_y),
    #                         font, 1.0, colors["Voting"], 2, cv2.LINE_AA)
def draw_spinebase_distance(frame, joints):
    if joints is None:
        return
    spine_base = joints[PyKinectV2.JointType_SpineBase]
    if spine_base.TrackingState != PyKinectV2.TrackingState_NotTracked:
        # Ambil posisi 3D
        spine_pos = [spine_base.Position.x, spine_base.Position.y, spine_base.Position.z]

        # Konversi ke depth space
        depth_point = kinect._mapper.MapCameraPointToDepthSpace(
            PyKinectV2._CameraSpacePoint(*spine_pos)
        )

        if np.isfinite(depth_point.x) and np.isfinite(depth_point.y):
            text = f"Distance: {spine_pos[2]:.2f} m"
            pos_x = int(depth_point.x)
            pos_y = int(depth_point.y) + 40  # Tampilkan sedikit di bawah titik spine base
            cv2.putText(frame, text, (pos_x, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

def main():
    frame_buffer = []
    last_prediction = "Unknown"
    start_time = None
    prediction_enabled = False
    frame_count = 0  # Counter untuk nomor frame
    previous_time = None  # Untuk perhitungan FPS
    fps = 0.0  # Inisialisasi FPS dengan nilai default
    last_depth_frame = None  # Untuk pemeriksaan frame duplikat


    # Inisialisasi status awal untuk setiap joint
    joint_initial_detection = {joint: False for joint in range(PyKinectV2.JointType_Count)}

    # Buat CSV baru + tulis header hanya 1 kali
    csv_filename = "1_Membawa_Pram.csv"
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Timestamp", "ANN", "SVM", "DTree", "Hard Voting", "Soft Voting", "Weighted Voting"])

    while True:
        if kinect.has_new_depth_frame():
            depth_frame = kinect.get_last_depth_frame()

            # *** Pemeriksaan Frame Duplikat ***
            if last_depth_frame is not None and np.array_equal(depth_frame, last_depth_frame):
                continue
            last_depth_frame = depth_frame.copy()

            # *** Perhitungan FPS ***
            current_time = time.perf_counter()
            if previous_time is not None:
                delta_time = current_time - previous_time
                if delta_time > 0:
                    fps = 1 / delta_time
            previous_time = current_time

            depth_image = depth_frame.reshape((424, 512)).astype(np.uint16)
            depth_image_normalized = np.uint8(depth_image / np.max(depth_image) * 255)
            depth_image_bgr = cv2.cvtColor(depth_image_normalized, cv2.COLOR_GRAY2BGR)

            if kinect.has_new_body_frame():
                bodies = kinect.get_last_body_frame()
                color_frame = kinect.get_last_color_frame()
                color_image = color_frame.reshape((1080, 1920, 4)).astype(np.uint8)
                color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGRA2BGR)
                color_image_resized = cv2.resize(color_image_rgb, (0, 0), fx=0.39, fy=0.39)

                joints = None
                if bodies is not None:
                    for i in range(kinect.max_body_count):
                        body = bodies.bodies[i]
                        if body.is_tracked:
                            joints = body.joints
                            break

                # Cek waktu untuk aktifkan prediksi
                if joints is not None:
                    if start_time is None:
                        start_time = time.time()  # Catat waktu deteksi pertama
                        print("[INFO] Skeleton terdeteksi. Mulai pengambilan data...")
                    elapsed = time.time() - start_time
                    if elapsed > 15:
                        print("\n[INFO] Pengambilan data selesai. Program berhenti otomatis.")
                        break

                    prediction_enabled = True
                else:
                    start_time = None
                    prediction_enabled = False
                    frame_buffer.clear()

                # Proses data jika ada skeleton
                if joints is not None:
                    with ThreadPoolExecutor() as executor:
                        # Jalankan ekstraksi fitur secara paralel
                        future_positions = executor.submit(extract_relative_positions, joints)
                        future_angles = executor.submit(extract_joint_angles, joints)

                        # Tunggu hasil ekstraksi
                        joint_positions = future_positions.result()
                        joint_angles = future_angles.result()

                    # Gabungkan hasil fitur
                    frame_data = np.array(joint_positions).flatten().tolist() + joint_angles
                    frame_buffer.append(frame_data)
                    frame_count += 1

                    # Lakukan prediksi jika sudah 1 detik
                    if prediction_enabled and len(frame_buffer) >= 5:
                        buffer = frame_buffer[-5:]  # Ambil 5 frame terbaru
                        run_parallel_predictions(buffer, frame_count, csv_filename)

                        current_time_display = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

                    # Gambar skeleton dan label
                    draw_skeleton(depth_image_bgr, joints, {})
                cv2.imshow('RGB Camera', color_image_resized)

            # Tampilkan FPS di layar
            cv2.putText(depth_image_bgr,
                        f"FPS: {fps:.0f}", # | Frame: {frame_count}",
                        (430, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            draw_predictions_on_frame(depth_image_bgr, joints)
            draw_spinebase_distance(depth_image_bgr, joints)

            cv2.imshow('Depth with Skeleton', depth_image_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    kinect.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()