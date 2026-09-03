import re
from googleapiclient.discovery import build
from django.shortcuts import render
from transformers import pipeline

# 1. Memuat model RoBERTa secara global dari Hugging Face
analisis_sentimen = pipeline(
    "sentiment-analysis", 
    model="w11wo/indonesian-roberta-base-sentiment-classifier"
)

# Ganti teks ini dengan API Key yang Anda dapatkan di Langkah 1
YOUTUBE_API_KEY = 'AIzaSyCjSPoE0C4dcHsh5ECE95so8HXSSolFb5Y' 

def ambil_komentar_youtube(video_id):
    """Fungsi pembantu untuk menghubungi API YouTube"""
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    
    # Meminta data komentar teratas (batasi 15 komentar untuk contoh)
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=15,
        textFormat="plainText"
    )
    response = request.execute()
    
    komentar_list = []
    for item in response['items']:
        teks_komentar = item['snippet']['topLevelComment']['snippet']['textDisplay']
        komentar_list.append(teks_komentar)
        
    return komentar_list

def cek_sentimen_youtube(request):
    hasil_analisis = []
    url_input = ""
    
    if request.method == 'POST':
        url_input = request.POST.get('url_youtube', '')
        
        if url_input:
            # POLA BARU: Bisa membaca format watch?v=, youtu.be, dan shorts
            cari_id = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", url_input)
            
            if cari_id:
                # PERHATIKAN: Ubah group(0) menjadi group(1)
                video_id = cari_id.group(1) 
                
                try:
                    # Panggil API YouTube
                    daftar_komentar = ambil_komentar_youtube(video_id)
                    
                    # Jika tidak ada komentar (misal dinonaktifkan)
                    if not daftar_komentar:
                        hasil_analisis.append({'teks': 'Tidak ada komentar pada video ini.', 'sentimen': '-', 'skor': 0})
                    
                    # Masukkan setiap komentar ke model AI
                    for teks in daftar_komentar:
                        prediksi = analisis_sentimen(teks)[0]
                        label_asli = prediksi['label'] 
                        
                        if label_asli == 'positive':
                            label_ramah = "😊 Positif"
                        elif label_asli == 'negative':
                            label_ramah = "😡 Negatif"
                        else:
                            label_ramah = "😐 Netral"
                            
                        # Simpan data ke dalam dictionary untuk HTML
                        hasil_analisis.append({
                            'teks': teks,
                            'sentimen': label_ramah,
                            'skor': round(prediksi['score'] * 100, 1)
                        })
                except Exception as e:
                    # Menangkap error jika API YouTube bermasalah
                    print(f"Error API: {e}")
                    hasil_analisis.append({'teks': f'Terjadi kesalahan API: {e}', 'sentimen': 'Error', 'skor': 0})
                
    # Mengirim data ke antarmuka HTML[cite: 1]
    return render(request, 'sentimen_yt.html', {
        'hasil_analisis': hasil_analisis,
        'url_input': url_input
    })