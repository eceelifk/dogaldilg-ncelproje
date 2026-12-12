# BLG452 – Veri Madenciliği Dönem Projesi: Mushroom Classification

- **Üniversite / Bölüm:** İstanbul Rumeli Üniversitesi – Bilgisayar Mühendisliği
- **Ders:** BLG452 – Veri Madenciliği
- **Ders Sorumlusu:** Dr. Öğr. Üyesi Somaiyeh Dehghan
- **Öğrenci:** Elif Kavak (231201024)

---

## 1. Projenin Amacı

Bu projenin amacı, **Mushroom** veri setini kullanarak farklı makine öğrenmesi algoritmaları ile sınıflandırma modelleri geliştirmek ve mantarların **yenilebilir (`e` – edible)** veya **zehirli (`p` – poisonous)** olarak sınıflandırılmasında bu modellerin performanslarını karşılaştırmalı olarak analiz etmektir.

Zehirli bir mantarın yanlışlıkla yenilebilir olarak tahmin edilmesi (**False Negative**) ciddi sağlık ve yaşam riski taşıdığından, modeller yalnızca genel doğruluk (Accuracy) üzerinden değil, aynı zamanda **Precision**, **Recall**, **F1-score** ve **Confusion Matrix** bulguları birlikte değerlendirilerek karşılaştırılmıştır.

---

## 2. Kullanılan Veri Seti ve Özellikleri

- **Kaggle:** https://www.kaggle.com/datasets/uciml/mushroom-classification
- **UCI Machine Learning Repository:** https://archive.ics.uci.edu/dataset/73/mushroom
- **Dosya:** `mushrooms.csv`

### Veri Seti Özeti
- **Toplam Örnek Sayısı:** 8.124 satır
- **Özellik Sayısı:** 22 bağımsız kategorik değişken (`cap-shape`, `cap-surface`, `cap-color`, `bruises`, `odor`, `gill-color`, `stalk-root`, `spore-print-color`, `habitat` vb.)
- **Hedef Değişken (`class`):**
  - `e` (Yenilebilir / Edible): **4.208** örnek (**%51.80**)
  - `p` (Zehirli / Poisonous): **3.916** örnek (**%48.20**)
- **Eksik Veri Analizi:**
  - Standart `NaN`/`null` değer bulunmamaktadır.
  - Ancak `stalk-root` özelliğinde UCI dokümantasyonunda belirtildiği üzere **2.480 adet `'?'`** değeri (**%30.53**) yer almaktadır. Bu değerlerin sınıf dağılımıyla anlamlı bir ilişkisi bulunduğundan (1.760 zehirli, 720 yenilebilir) ve veri setinin orijinal yapısı korunmak istendiğinden `'?'` ayrı bir kategori (bilinmeyen/eksik) olarak tutulmuştur.
  - `veil-type` özelliği tüm satırlarda tek bir değer (`p`) içermektedir; veri setinin 22 özelliklik orijinal yapısı korunmuştur.

---

## 3. Veri Ön İşleme ve Train-Test Ayrımı

### Train-Test Ayrımı
- Veri seti **%80 Eğitim (6.499 örnek)** ve **%20 Test (1.625 örnek)** olarak ayrılmıştır.
- `random_state=42` ve `stratify=y` (**Tabakalı Örnekleme / Stratified Sampling**) kullanılarak sınıf dağılım oranları her iki kümede korunmuştur:
  - **Eğitim Seti:** 3.366 Yenilebilir (%51.79), 3.133 Zehirli (%48.21)
  - **Test Seti:** 842 Yenilebilir (%51.82), 783 Zehirli (%48.18)

### Veri Sızıntısını Önleme ve Algoritmaya Özgü Kodlama
Tüm kategorik dönüşümler `scikit-learn` `Pipeline` yapısı içinde tanımlanmış, **yalnızca eğitim seti (`X_train`) üzerinde `fit` edilmiş** ve test setine yalnızca öğrenilen dönüşüm uygulanmıştır. Hedef değişken açıkça `e -> 0` (Yenilebilir) ve `p -> 1` (Zehirli, pozitif sınıf) olarak kodlanmıştır.

- **Karar Ağaçları & Rastgele Ormanlar:** `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` (22 özellik)
- **Naive Bayes (`CategoricalNB`):** Eğitim setindeki kategorileri negatif olmayan tam sayılara (`0..k-1`) eşleyen ve olası bilinmeyen kategorileri eğitim setinin en sık değerine güvenli biçimde atayan `SafeCategoricalEncoder` (22 özellik)
- **K-en Yakın Komşu (KNN):** Kategoriler arasındaki yapay sayısal sıralama ve mesafe bozulmasını engellemek amacıyla `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (eğitim setinde 117 ikili özellik)

---

## 4. Kullanılan Makine Öğrenmesi Algoritmaları

| Algoritma | Scikit-Learn Sınıfı ve Parametreler |
|---|---|
| Karar Ağaçları | `DecisionTreeClassifier(random_state=42)` |
| Rastgele Ormanlar | `RandomForestClassifier(n_estimators=100, random_state=42)` |
| Naive Bayes | `CategoricalNB()` (varsayılan parametreler) |
| K-en Yakın Komşu | `KNeighborsClassifier(n_neighbors=5)` |

---

## 5. Performans Metrikleri ve Sonuç Tablosu

Tüm metrikler **1.625 örnekli test seti** üzerinde, zehirli mantar sınıfı (`p = 1`) pozitif sınıf (`pos_label=1`) kabul edilerek hesaplanmıştır:

| Model | Accuracy | F1-score | Precision | Recall |
|---|---|---|---|---|
| Karar Ağaçları | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Rastgele Ormanlar | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Naive Bayes | 0.9458 | 0.9410 | 0.9901 | 0.8966 |
| K-en Yakın Komşu | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Karmaşıklık Matrisi (Confusion Matrix) Özeti

| Model | TN (Doğru Yenilebilir) | FP (Yanlış Zehirli) | FN (Kaçırılan Zehirli) | TP (Doğru Zehirli) |
|---|---|---|---|---|
| Karar Ağaçları | 842 | 0 | 0 | 783 |
| Rastgele Ormanlar | 842 | 0 | 0 | 783 |
| Naive Bayes | 835 | 7 | 81 | 702 |
| K-en Yakın Komşu | 842 | 0 | 0 | 783 |

![Confusion Matrices](confusion_matrices.png)

![Model Performans Karşılaştırması](model_comparison.png)

---

## 6. Model Karşılaştırması ve Değerlendirme

- **Karar Ağaçları ve Rastgele Ormanlar:** Veri setinde özellikle `odor`, `gill-color`, `spore-print-color` ve `gill-size` gibi morfolojik özellikler sınıfları kural tabanlı olarak yüksek doğrulukla ayırabilmektedir. Karar Ağacı (derinlik: 7, yaprak: 20) ve 100 ağaçtan oluşan Rastgele Ormanlar test setinde sıfır hata (**FP = 0, FN = 0**) ile **1.0000** başarım elde etmiştir.
- **K-en Yakın Komşu (KNN):** Nominal değişkenlere **One-Hot Encoding** uygulanarak yapay sıralama sorunu giderildiğinde, sınıfların 117 boyutlu özellik uzayında belirgin kümeler oluşturduğu görülmüş ve KNN de **1.0000** başarım (**FP = 0, FN = 0**) sağlamıştır.
- **Naive Bayes:** Özelliklerin sınıf verildiğinde birbirinden koşullu bağımsız olduğu varsayımı, biyolojik olarak ilişkili mantar niteliklerinde ihlal edilmektedir. Bu nedenle **0.9458** doğrulukta kalmış ve **81 zehirli mantarı yenilebilir olarak tahmin etmiştir (`FN = 81`, `Recall = 0.8966`)**.
- **En İyi Model Seçimi:** Test setinde üç model eşit olarak `1.0000` skor elde etmiştir. Tek bir eğitim-test ayrımından yola çıkarak herhangi bir modelin doğadaki tüm görülmemiş türlerde kusursuz olacağı iddia edilemez. Bununla birlikte, tek bir karar ağacına kıyasla daha düşük varyans ve daha güçlü genelleme potansiyeli sunması, KNN'ye kıyasla ise tahmin aşamasında daha verimli olması nedeniyle **Rastgele Ormanlar (Random Forest)** en dengeli ve güvenilir model olarak öne çıkmaktadır.

---

## 7. Proje Dosya Yapısı

```text
elif_kavak_dm_proje/
├── elif_kavak_dm_kod.ipynb   # Çalıştırılmış Jupyter Notebook (kod, çıktılar ve grafikler)
├── elif_kavak_dm_rapor.pdf   # Akademik proje raporu (3 sayfa, Calibri 10 pt)
├── README.md                 # Proje dokümantasyonu
├── requirements.txt          # Gerekli Python kütüphaneleri
├── mushrooms.csv             # Orijinal Mushroom veri seti
├── confusion_matrices.png    # 4 modelin 2x2 Confusion Matrix görseli (300 DPI)
└── model_comparison.png      # 4 modelin performans karşılaştırma grafiği (300 DPI)
```

---

## 8. Kurulum ve Çalıştırma Adımları

1. Gerekli Python kütüphanelerini kurun:
   ```bash
   pip install -r requirements.txt
   ```
2. Proje klasöründe Jupyter Notebook'u başlatın:
   ```bash
   jupyter notebook elif_kavak_dm_kod.ipynb
   ```
3. Tüm hücreleri sırasıyla çalıştırın (`Kernel -> Restart & Run All`). Notebook çalıştırıldığında sonuç tablosu üretilir ve `confusion_matrices.png` ile `model_comparison.png` dosyaları otomatik olarak 300 DPI çözünürlükte kaydedilir.

### Gerekli Python Kütüphaneleri
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `jupyter`, `ipykernel`, `nbformat`, `nbconvert`
