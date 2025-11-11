import os

import mysql.connector
import neurokit2 as nk
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch


def save_to_db(db_config, data_dir="dataset"):
    print(f"Starting database save process for directory: {data_dir}")

    conn = None
    cursor = None

    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        print("Successfully connected to the database.")

        if not os.path.isdir(data_dir):
            print(
                f"Error: Directory '{data_dir}' not found. Please create it and add CSV files."
            )
            return

        for filename in os.listdir(data_dir):
            if filename.endswith(".csv"):
                table_name = os.path.splitext(filename)[0]
                file_path = os.path.join(data_dir, filename)
                print(f"Processing {filename}...")

                try:
                    df = pd.read_csv(
                        file_path,
                        header=None,
                        usecols=[2, 6],
                        names=["timestamp", "value"],
                        dtype=str,
                    )

                    if df.empty:
                        print(f"Skipping empty file: {filename}")
                        continue

                except pd.errors.EmptyDataError:
                    print(f"Skipping empty or malformed file: {filename}")
                    continue
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
                    continue

                columns_definition = ", ".join([f"`{col}` TEXT" for col in df.columns])
                create_table_query = (
                    f"CREATE TABLE IF NOT EXISTS `{table_name}` ({columns_definition});"
                )
                cursor.execute(create_table_query)
                print(f"Ensured table `{table_name}` exists.")

                data_to_insert = [tuple(row) for row in df.to_numpy()]

                placeholders = ", ".join(["%s"] * len(df.columns))
                insert_query = f"INSERT INTO `{table_name}` (timestamp, value) VALUES ({placeholders})"

                cursor.executemany(insert_query, data_to_insert)

                conn.commit()
                print(
                    f"Imported {len(data_to_insert)} rows from {filename} into table `{table_name}`"
                )

        print("All CSVs imported successfully!")

    except mysql.connector.Error as err:
        print(f"Database connection error: {err}")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()
            print("Database connection closed.")


def load_from_db(db_config, table):
    conn = mysql.connector.connect(**db_config)

    try:
        query = f"SELECT * FROM {table} ORDER BY timestamp ASC;"
        data = pd.read_sql(query, conn)

        data["timestamp"] = pd.to_datetime(data["timestamp"])

        start_time = data["timestamp"].iloc[0]
        data["time_ms"] = (data["timestamp"] - start_time).dt.total_seconds() * 1000
        data["time_ms"] = data["time_ms"].astype(int)
        data = data[["time_ms", "value"]]
        print(len(data))
        return data

    finally:
        conn.close()


def compute_fft(signal, fs, plot=True):
    print(np.mean(signal))
    signal = signal - np.mean(signal)

    fft_result = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal), 1 / fs)

    half_n = len(freqs) // 2
    freqs = freqs[:half_n]
    magnitude = np.abs(fft_result[:half_n]) * 2 / len(signal)

    if plot:
        plt.figure(figsize=(10, 5))
        plt.plot(freqs, magnitude, color="royalblue")
        plt.title("Frequency Spectrum")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.show()

    return freqs, magnitude


def apply_notch_filter(signal, fs, freq=50, quality=30):
    b, a = iirnotch(freq, quality, fs)
    return filtfilt(b, a, signal)


def butter_bandpass_filter(signal, lowcut=5, highcut=40, fs=200, order=2):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="band")

    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal


def create_fft_plot(freqs=200):
    plt.figure(figsize=(12, 6))
    table_names = [
        "ECG_samples_AD_arm_no_move",
        "ECG_samples_AD_arm_in_move",
        "ECG_samples_AD_chest_in_move",
        "ECG_samples_AD_chest_no_move",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, table in enumerate(table_names):
        print(f"\nProcessing dataset: {table}")
        data = load_from_db(db_config, table)
        data["value"] = pd.to_numeric(data["value"], errors="coerce")
        data = data.dropna(subset=["value"])
        ecg_values = data["value"].to_numpy()

        freqs, magnitude = compute_fft(ecg_values, 200, plot=False)

        axes[i].plot(freqs, magnitude, color="royalblue")
        axes[i].set_title(f"{table}")
        axes[i].set_xlabel("Frequency (Hz)")
        axes[i].set_ylabel("Amplitude")
        axes[i].grid(True)

    # Hide any unused subplots if table count < 4
    for j in range(len(table_names), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Wyniki analizy częstotliwości EKG", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    print("Starting main.py")

    db_config = {
        "host": "127.0.0.1",
        "user": "user",
        "password": "password",
        "database": "ecg_data",
    }

    data = load_from_db(db_config, "ECG_samples_AD_arm_in_move")

    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    data = data.dropna(subset=["value"])
    ecg_values = data["value"].to_numpy()
    time_ms = data["time_ms"].to_numpy()
    time_s = time_ms / 1000.0
    create_fft_plot()
    freqs, mag = compute_fft(ecg_values, 200)

    filtered_ecg = butter_bandpass_filter(
        ecg_values, lowcut=0.7, highcut=35, fs=200, order=6
    )
    filtered_ecg = apply_notch_filter(filtered_ecg, fs=200, freq=50)

    plt.figure(figsize=(12, 6))
    # plt.plot(time_s, ecg_values, label="Raw ECG", alpha=0.6)
    plt.plot(
        time_s, filtered_ecg, label="Filtered ECG (5–40 Hz)", color="red", linewidth=1
    )
    plt.title("ECG Signal Before and After Butterworth Filtering")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.show()

    r_peaks_df, info = nk.ecg_peaks(filtered_ecg, sampling_rate=200)
    r_peaks_indices = r_peaks_df.index[r_peaks_df["ECG_R_Peaks"] == 1].to_numpy()
    _, waves_peak = nk.ecg_delineate(
        filtered_ecg, r_peaks=r_peaks_indices, sampling_rate=200, method="peak"
    )
    plt.figure(figsize=(12, 6))
    plt.plot(time_s, filtered_ecg, label="Filtered ECG", color="red", linewidth=1)

    for wave, indices in waves_peak.items():
        if "Onset" in wave or "Offset" in wave:
            continue
        peak_times = time_s[indices]
        peak_values = filtered_ecg[indices]
        plt.scatter(peak_times, peak_values, label=wave, s=50)
    r_peak_times = time_s[r_peaks_indices]
    r_peak_values = filtered_ecg[r_peaks_indices]
    plt.scatter(
        r_peak_times,
        r_peak_values,
        label="ECG_R_Peaks",
        color="black",
        s=80,
        marker="x",
    )

    plt.title("Filtered ECG with Detected Waves")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.show()
    r_peak_times = time_s[r_peaks_indices]

    rr_intervals = np.diff(r_peak_times)
    print(rr_intervals)
    mean_rr = np.mean(rr_intervals)
    mean_hr = 60 / mean_rr
    print(f"Średnie tętno: {mean_hr:.2f} BPM")
