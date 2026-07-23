import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sys

class AnomalyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Derin Öğrenme ile Zaman Serisi Anomali Tespiti")
        self.root.geometry("1050x900")
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.file_path = None
        self.df = None

        top_frame = tk.Frame(root, padx=10, pady=10)
        top_frame.pack(fill=tk.X)

        self.btn_load = tk.Button(top_frame, text="CSV Dosyası Seç", command=self.load_file, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.lbl_file = tk.Label(top_frame, text="Dosya seçilmedi", font=("Arial", 10))
        self.lbl_file.pack(side=tk.LEFT, padx=5)

        self.btn_exit = tk.Button(top_frame, text="Uygulamayı Kapat", command=self.on_closing, bg="#f44336", fg="white", font=("Arial", 10, "bold"))
        self.btn_exit.pack(side=tk.RIGHT, padx=5)

        self.btn_run = tk.Button(top_frame, text="Anomali Tespit Et", command=self.detect_anomalies, bg="#2196F3", fg="white", font=("Arial", 10, "bold"), state=tk.DISABLED)
        self.btn_run.pack(side=tk.RIGHT, padx=5)

        param_frame = tk.LabelFrame(root, text=" Model Parametreleri ", font=("Arial", 10, "bold"), padx=10, pady=8)
        param_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(param_frame, text="Lookback (Pencere):", font=("Arial", 9)).pack(side=tk.LEFT, padx=5)
        self.entry_lookback = tk.Entry(param_frame, width=8, font=("Arial", 9))
        self.entry_lookback.insert(0, "10")
        self.entry_lookback.pack(side=tk.LEFT, padx=5)

        tk.Label(param_frame, text="Hassasiyet (Z-Score Katsayısı):", font=("Arial", 9)).pack(side=tk.LEFT, padx=15)
        self.entry_zscore = tk.Entry(param_frame, width=8, font=("Arial", 9))
        self.entry_zscore.insert(0, "3.0")
        self.entry_zscore.pack(side=tk.LEFT, padx=5)

        kpi_frame = tk.LabelFrame(root, text=" Analiz Özet Paneli (KPI) ", font=("Arial", 10, "bold"), padx=10, pady=10)
        kpi_frame.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_total_data = tk.Label(kpi_frame, text="Toplam Veri: -", font=("Arial", 10), fg="#333")
        self.lbl_total_data.pack(side=tk.LEFT, expand=True)

        self.lbl_total_anomaly = tk.Label(kpi_frame, text="Anomali Sayısı: -", font=("Arial", 10, "bold"), fg="#d9534f")
        self.lbl_total_anomaly.pack(side=tk.LEFT, expand=True)

        self.lbl_anomaly_ratio = tk.Label(kpi_frame, text="Anomali Oranı: -", font=("Arial", 10), fg="#f0ad4e")
        self.lbl_anomaly_ratio.pack(side=tk.LEFT, expand=True)

        self.lbl_mean_loss = tk.Label(kpi_frame, text="Ortalama Hata (Loss): -", font=("Arial", 10), fg="#0275d8")
        self.lbl_mean_loss.pack(side=tk.LEFT, expand=True)

        table_frame = tk.Frame(root, padx=10, pady=5)
        table_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(table_frame, text="Tespit Edilen Anomaliler Listesi:", font=("Arial", 11, "bold")).pack(anchor=tk.W)
        
        self.tree = ttk.Treeview(table_frame, columns=("Index", "Timestamp", "Value", "Status"), show="headings", height=7)
        self.tree.heading("Index", text="İndeks")
        self.tree.heading("Timestamp", text="Zaman / Tarih")
        self.tree.heading("Value", text="Değer")
        self.tree.heading("Status", text="Durum")
        self.tree.pack(fill=tk.BOTH, expand=True, pady=5)

        self.chart_frame = tk.Frame(root, padx=10, pady=5)
        self.chart_frame.pack(fill=tk.BOTH, expand=True)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            self.file_path = file_path
            try:
                self.df = pd.read_csv(file_path)
                self.lbl_file.config(text=file_path.split("/")[-1])
                self.btn_run.config(state=tk.NORMAL)
                self.reset_kpis()
                messagebox.showinfo("Başarılı", "Dosya başarıyla yüklendi!")
            except Exception as e:
                messagebox.showerror("Hata", f"Dosya okunamadı: {e}")

    def reset_kpis(self):
        self.lbl_total_data.config(text=f"Toplam Veri: {len(self.df)}")
        self.lbl_total_anomaly.config(text="Anomali Sayısı: -")
        self.lbl_anomaly_ratio.config(text="Anomali Oranı: -")
        self.lbl_mean_loss.config(text="Ortalama Hata (Loss): -")

    def detect_anomalies(self):
        if self.df is None:
            return

        try:
            try:
                lookback = int(self.entry_lookback.get())
                z_multiplier = float(self.entry_zscore.get())
            except ValueError:
                messagebox.showerror("Hata", "Lütfen lookback ve hassasiyet değerleri için geçerli sayılar girin!")
                return

            cols = self.df.columns
            time_col = cols[0]
            val_col = cols[1] if len(cols) > 1 else cols[0]

            data = self.df[[val_col]].values.astype(float)
            scaler = MinMaxScaler()
            data_scaled = scaler.fit_transform(data)

            if len(data_scaled) <= lookback:
                messagebox.showwarning("Uyarı", "Veri boyutu seçilen lookback değeri için çok kısa!")
                return

            def create_sequences(values, window_size):
                X = []
                for i in range(len(values) - window_size + 1):
                    X.append(values[i:(i + window_size)])
                return np.array(X)

            X_train = create_sequences(data_scaled, lookback)

            model = Sequential([
                LSTM(32, activation='relu', input_shape=(lookback, 1), return_sequences=False),
                RepeatVector(lookback),
                LSTM(32, activation='relu', return_sequences=True),
                TimeDistributed(Dense(1))
            ])
            model.compile(optimizer='adam', loss='mse')
            model.fit(X_train, X_train, epochs=3, batch_size=32, verbose=0)

            X_pred = model.predict(X_train, verbose=0)
            train_mae_loss = np.mean(np.abs(X_pred - X_train), axis=1)

            loss_mean = np.mean(train_mae_loss)
            loss_std = np.std(train_mae_loss)
            threshold = loss_mean + (z_multiplier * loss_std)

            anomalies = []
            self.df['Anomaly'] = False
            
            for i in range(len(train_mae_loss)):
                if train_mae_loss[i] > threshold:
                    idx = i + lookback - 1
                    self.df.loc[idx, 'Anomaly'] = True
                    anomalies.append((idx, self.df.loc[idx, time_col], self.df.loc[idx, val_col]))

            total_data = len(self.df)
            total_anom = len(anomalies)
            ratio = (total_anom / total_data) * 100 if total_data > 0 else 0
            avg_loss = np.mean(train_mae_loss)

            self.lbl_total_data.config(text=f"Toplam Veri: {total_data}")
            self.lbl_total_anomaly.config(text=f"Anomali Sayısı: {total_anom}")
            self.lbl_anomaly_ratio.config(text=f"Anomali Oranı: %{ratio:.2f}")
            self.lbl_mean_loss.config(text=f"Ort. Hata: {avg_loss:.4f}")

            for row in self.tree.get_children():
                self.tree.delete(row)

            for item in anomalies:
                self.tree.insert("", tk.END, values=(item[0], item[1], item[2], "Anomali 🚨"))

            self.plot_results(val_col, time_col)
            messagebox.showinfo("Tamamlandı", f"Analiz bitti. Toplam {total_anom} anomali tespit edildi.")

        except Exception as e:
            messagebox.showerror("Hata", f"Anomali tespiti sırasında hata oluştu:\n{e}")

    def plot_results(self, val_col, time_col):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(10, 2.2))
        ax.plot(self.df.index, self.df[val_col], label='Normal Veri', color='blue', alpha=0.6)
        
        anomaly_df = self.df[self.df['Anomaly'] == True]
        ax.scatter(anomaly_df.index, anomaly_df[val_col], color='red', label='Anomali', zorder=5)
        
        ax.set_title("Zaman Serisi ve LSTM Anomali Tespiti")
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def on_closing(self):
        if messagebox.askokcancel("Çıkış", "Uygulamadan çıkmak istediğinize emin misiniz?"):
            self.root.destroy()
            sys.exit()

if __name__ == "__main__":
    root = tk.Tk()
    app = AnomalyApp(root)
    root.mainloop()