import cv2
import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import simpledialog, messagebox
from datetime import datetime
from pathlib import Path
import time
import sys

# ================= PYINSTALLER PATH =================
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# ================= APP DATA DIR =================
def app_data_dir():
    base = Path.home() / "Documents" / "FaceAttendanceSystem"
    base.mkdir(parents=True, exist_ok=True)
    return base

# ================= CONFIG =================
BASE_DIR = app_data_dir()
DATASET_DIR = BASE_DIR / "face_dataset"
ATTENDANCE_DIR = BASE_DIR / "attendance_logs"

FACE_SIZE = (200, 200)
THRESHOLD = 60
ATTENDANCE_DURATION = 20
DETECTION_FRAMES_REQUIRED = 12

SESSION_FILE = None

# ================= GLOBAL MODELS =================
recognizer = cv2.face.LBPHFaceRecognizer_create()
label_map = {}

# ================= HAARCASCADE LOAD =================
def load_haarcascade():
    bundled = resource_path("haarcascade_frontalface_default.xml")
    if os.path.exists(bundled):
        return cv2.CascadeClassifier(bundled)

    cascade = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.exists(cascade):
        return cv2.CascadeClassifier(cascade)

    messagebox.showerror("Fatal Error", "Haarcascade file not found.")
    sys.exit(1)

face_cascade = load_haarcascade()

# ================= UTILS =================
def ensure_dirs():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)

def open_camera_or_warn():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror(
            "Camera Error",
            "Camera access blocked.\n\nSystem Settings → Privacy & Security → Camera"
        )
        return None
    cv2.startWindowThread()
    return cap

# ================= TRAIN MODEL =================
def train_model():
    faces, labels = [], []
    label_map.clear()
    label_id = 0

    for person in sorted(os.listdir(DATASET_DIR)):
        person_path = DATASET_DIR / person
        if not person_path.is_dir():
            continue

        images = os.listdir(person_path)
        if len(images) < 5:
            continue

        label_map[label_id] = person

        for img in images:
            gray = cv2.imread(str(person_path / img), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            gray = cv2.resize(gray, FACE_SIZE)
            faces.append(gray)
            labels.append(label_id)

        label_id += 1

    # ✅ ALLOW SINGLE PERSON TRAINING
    if len(faces) >= 5:
        recognizer.train(faces, np.array(labels))
        return True

    return False


# ================= DATASET =================
def record_dataset():
    name = simpledialog.askstring("Name", "Enter your name:")
    if not name:
        return

    person_dir = DATASET_DIR / name
    person_dir.mkdir(exist_ok=True)

    cap = open_camera_or_warn()
    if cap is None:
        return

    img_count = 0
    last_capture = 0
    CAPTURE_INTERVAL = 0.35
    total_images = 60
    directions = ["LOOK FRONT", "LOOK LEFT", "LOOK RIGHT", "LOOK UP", "LOOK DOWN"]

    while img_count < total_images:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0 and time.time() - last_capture > CAPTURE_INTERVAL:
            x, y, w, h = faces[0]
            roi = gray[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            face = cv2.resize(roi, FACE_SIZE)

            cv2.imwrite(str(person_dir / f"{name}_{img_count}.jpg"), face)
            img_count += 1
            last_capture = time.time()
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.putText(frame, directions[(img_count//12)%5], (20,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.putText(frame, f"{img_count}/60", (20,70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow("Recording Dataset", frame)
        cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()
    train_model()
    messagebox.showinfo("Done", f"Dataset recorded for {name}")

# ================= ATTENDANCE =================
def take_attendance():
    global SESSION_FILE


    trained = train_model()
    if not trained:
        messagebox.showwarning(
            "Model Not Ready",
            "Face model not trained.\nPlease record dataset first."
        )
        return


    if not DATASET_DIR.exists() or not any(DATASET_DIR.iterdir()):
        messagebox.showwarning("No Dataset", "No face dataset found. Record faces first.")
        return

    cap = open_camera_or_warn()
    if cap is None:
        return

    cv2.namedWindow("Taking Attendance", cv2.WINDOW_NORMAL)  # ✅ ADD THIS

    frame_counts = {}
    marked_names = set()
    detected_any_face = False

    start_time = time.time()

    while time.time() - start_time < ATTENDANCE_DURATION:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        elapsed = time.time() - start_time
        remaining = max(0, ATTENDANCE_DURATION - int(elapsed))

        cv2.putText(
            frame,
            f"Time Left: {remaining}s",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        for (x, y, w, h) in faces:
            detected_any_face = True

            face = cv2.resize(gray[y:y+h, x:x+w], FACE_SIZE)
            if not recognizer.empty():
                label, conf = recognizer.predict(face)
            else:
                continue

            name = "UNKNOWN"

            if conf < THRESHOLD and label in label_map:
                predicted_name = label_map[label]
                frame_counts[predicted_name] = frame_counts.get(predicted_name, 0) + 1

                if frame_counts[predicted_name] >= DETECTION_FRAMES_REQUIRED:
                    marked_names.add(predicted_name)

                name = predicted_name

            color = (0,255,0) if name != "UNKNOWN" else (0,0,255)
            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, name, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Taking Attendance", frame)
        cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()

    if not detected_any_face:
        messagebox.showwarning("No Face", "No face detected")
        return

    if marked_names:
        for name in marked_names:
            mark_attendance(name)

        messagebox.showinfo(
            "Attendance Marked",
            "Attendance marked for:\n" + "\n".join(marked_names)
        )
    else:
        messagebox.showwarning(
            "No Match",
            "Faces detected but no recognized person"
        )


# ================= ATTENDANCE CSV =================
def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_now = now.strftime("%H:%M:%S")

    if not os.path.exists(SESSION_FILE):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
    else:
        df = pd.read_csv(SESSION_FILE)

    # ✅ check if same person already marked today
    mask = (df["Name"] == name) & (df["Date"] == date)

    if mask.any():
        # 🔄 update time only
        df.loc[mask, "Time"] = time_now
    else:
        # ➕ first time entry
        df.loc[len(df)] = [name, date, time_now]

    df.to_csv(SESSION_FILE, index=False)


# ================= VIEW =================
def view_attendance():
    if not os.path.exists(SESSION_FILE):
        messagebox.showwarning("No Data", "No attendance records found")
        return

    win = tk.Toplevel()
    win.title("Attendance List")
    win.geometry("520x420")

    listbox = tk.Listbox(win, width=60, height=18,
                         bg="#121212", fg="lime",
                         font=("Consolas", 10))
    listbox.pack(pady=10)

    df = pd.read_csv(SESSION_FILE)
    for _, row in df.iterrows():
        listbox.insert(tk.END, f"{row['Name']} | {row['Date']} | {row['Time']}")

    tk.Button(win, text="⬅ Back", command=win.destroy).pack(pady=10)

# ================= GUI =================
def main():
    global SESSION_FILE
    ensure_dirs()

    SESSION_FILE = f"{ATTENDANCE_DIR}/attendance_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"

    root = tk.Tk()
    root.title("Face Attendance System")
    root.geometry("640x520")
    root.configure(bg="#020617")
    root.resizable(False, False)

    header = tk.Frame(root, bg="#020617")
    header.pack(pady=25)

    tk.Label(header, text="FACE ATTENDANCE",
             fg="white", bg="#020617",
             font=("Segoe UI", 26, "bold")).pack()

    card = tk.Frame(root, bg="#0f172a")
    card.pack(padx=80, pady=30, fill=tk.BOTH, expand=True)

    def styled_button(text, cmd, color):
        b = tk.Label(card, text=text, bg=color, fg="white",
                     font=("Segoe UI",13,"bold"),
                     height=2, cursor="hand2")
        b.pack(fill=tk.X, padx=35, pady=10)
        b.bind("<Button-1>", lambda e: cmd())

    styled_button("📷  Record Face Dataset", record_dataset, "#2563eb")
    styled_button("✅  Take Attendance", take_attendance, "#16a34a")
    styled_button("📄  View Attendance List", view_attendance, "#f59e0b")

    root.mainloop()

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
