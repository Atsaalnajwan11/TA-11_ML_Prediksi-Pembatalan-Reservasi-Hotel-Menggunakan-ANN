# TA-11: Prediksi Pembatalan Reservasi Hotel Menggunakan ANN

Dataset: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Isi folder
- `TA11_ANN_Hotel.ipynb`: EDA, preprocessing, model, training, grafik, evaluasi
- `app.py`: aplikasi Streamlit
- `model/`: model dan scaler hasil training
- `data/hotel_bookings.csv`: dataset

## Cara menjalankan (Python 3.12)
    pip install -r requirements.txt jupyter
    jupyter notebook TA11_ANN_Hotel.ipynb
    streamlit run app.py

## Hasil pada data uji
Akurasi 85,0%, F1 kelas Batal 0,782, ROC AUC 0,924.
Pada baris uji yang tidak muncul di data latih: akurasi 81,4%, F1 kelas Batal 0,616.
