import cv2
import mediapipe as mp
import numpy as np
from scipy import signal, fftpack
import time

# ------------------- POS Algorithm -------------------
def POS_algorithm(rgb_values):
    """
    Implements the Plane-Orthogonal-to-Skin (POS) algorithm for rPPG extraction.
    Input: Nx3 array of normalized RGB values
    Output: 1D PPG signal
    """
    rgb_values = np.array(rgb_values)
    rgb_values = (rgb_values - np.mean(rgb_values, axis=0)) / np.std(rgb_values, axis=0)
    H = np.array([[0, 1, -1], [-2, 1, 1]])
    S = np.dot(H, rgb_values.T)
    std = np.std(S, axis=1)
    P = S[0] / std[0] - S[1] / std[1]
    return P


# ------------------- Heart Rate Extraction -------------------
def extract_heart_rate(ppg_signal, fps):
    """
    Extracts heart rate (in BPM) from a PPG signal using FFT.
    """
    if len(ppg_signal) < fps * 5:  # Require at least 5 seconds of data
        return None

    ppg_signal = signal.detrend(ppg_signal)
    freqs = fftpack.fftfreq(len(ppg_signal), d=1.0 / fps)
    fft_mag = np.abs(fftpack.fft(ppg_signal))

    # Bandpass range: 0.7–4 Hz (≈40–240 BPM)
    valid_idx = np.where((freqs >= 0.7) & (freqs <= 4))
    freqs = freqs[valid_idx]
    fft_mag = fft_mag[valid_idx]

    if len(freqs) == 0:
        return None

    peak_freq = freqs[np.argmax(fft_mag)]
    bpm = 60 * peak_freq
    return bpm


# ------------------- Main Function -------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access camera.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30  # Default fallback

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

    buffer_size = int(fps * 10)  # 10-second buffer
    r_values, g_values, b_values = [], [], []
    heart_rate = None
    last_update_time = time.time()

    print("Starting rPPG heart rate estimation. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            h, w, _ = frame.shape
            face_landmarks = results.multi_face_landmarks[0]

            # Example ROI: forehead (landmarks 10, 338, 297, 332)
            points = [10, 338, 297, 332, 284, 251]
            roi_coords = [(int(face_landmarks.landmark[p].x * w),
                           int(face_landmarks.landmark[p].y * h)) for p in points]

            x_coords, y_coords = zip(*roi_coords)
            x1, y1, x2, y2 = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
            roi = frame[y1:y2, x1:x2]

            if roi.size != 0:
                r_mean = np.mean(roi[:, :, 2])
                g_mean = np.mean(roi[:, :, 1])
                b_mean = np.mean(roi[:, :, 0])

                r_values.append(r_mean)
                g_values.append(g_mean)
                b_values.append(b_mean)

                if len(r_values) > buffer_size:
                    r_values.pop(0)
                    g_values.pop(0)
                    b_values.pop(0)

        # Update BPM every 2 seconds
        if time.time() - last_update_time > 2 and len(r_values) > fps * 5:
            rgb_array = np.column_stack((r_values, g_values, b_values))
            ppg_signal = POS_algorithm(rgb_array)
            bpm = extract_heart_rate(ppg_signal, fps)
            if bpm:
                heart_rate = bpm
            last_update_time = time.time()

        # Display heart rate on frame
        if heart_rate:
            cv2.putText(frame, f"Heart Rate: {heart_rate:.1f} BPM", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # cv2.imshow("rPPG Heart Rate Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
