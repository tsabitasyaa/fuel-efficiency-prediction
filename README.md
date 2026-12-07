# Prediksi Efisiensi BBM – GUI Streamlit

1. Ekstrak hasil Kaggle (`fuel_efficiency_results.zip`) ke subfolder bernama `fuel_efficiency_results` di sebelah `app.py` (file model.npz harus berada langsung di dalam subfolder itu).
2. Buka terminal pada folder ini. Jalankan `python -m pip install -r requirements.txt`, lalu `python -m streamlit run app.py`.
3. Gunakan menu Beranda, Prediksi, Clustering, Fungsi Keanggotaan, Evaluasi. Uji satu baris dari simulation_input.csv dan bandingkan dengan simulation_result.csv. Tahun 70–82 harus diubah menjadi 1970–1982 saat mengisi GUI.
4. Untuk deployment, unggah app.py, inference.py, requirements.txt, README.md, dan folder hasil Kaggle ke GitHub. Pastikan hak akses dataset (UCI Auto MPG, CC BY 4.0) dan atribusi terjaga. Buka https://share.streamlit.io dan pilih repository, branch main, file app.py.

Model berasal dari notebook; tidak ada pelatihan ulang. Nilai di luar rentang train mendapat peringatan. Firing strength dihitung secara stabil dalam domain log.

Sumber dataset: UCI Auto MPG, https://doi.org/10.24432/C5859H.
