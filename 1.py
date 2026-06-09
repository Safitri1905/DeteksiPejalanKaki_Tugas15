import cv2
import imutils

# Inisialisasi HOG Descriptor
hog = cv2.HOGDescriptor()

# Menggunakan model pendeteksi manusia bawaan OpenCV
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Membaca gambar
image = cv2.imread("img.png")

# Cek apakah gambar berhasil dibaca
if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# Resize gambar
image = imutils.resize(
    image,
    width=min(400, image.shape[1])
)

# Deteksi manusia
(regions, _) = hog.detectMultiScale(
    image,
    winStride=(4, 4),
    padding=(4, 4),
    scale=1.05
)

# Menggambar kotak pada manusia yang terdeteksi
for (x, y, w, h) in regions:
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

# Menampilkan jumlah deteksi
print("Jumlah pejalan kaki terdeteksi:", len(regions))

# Menampilkan hasil
cv2.imshow("Deteksi Pejalan Kaki", image)

cv2.waitKey(0)
cv2.destroyAllWindows()