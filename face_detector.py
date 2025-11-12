import argparse
import os
import shutil
import sys
import tempfile
from typing import Tuple

import cv2


def parse_args() -> argparse.Namespace:
	args = argparse.ArgumentParser(
		description="Kameradan insan yüzü algılama (OpenCV Haar Cascade)"
	)
	args.add_argument(
		"--camera",
		type=int,
		default=0,
		help="Kamera indeksi (varsayılan: 0)",
	)
	args.add_argument(
		"--scale",
		type=float,
		default=1.1,
		help="Haar scaleFactor (varsayılan: 1.1)",
	)
	args.add_argument(
		"--neighbors",
		type=int,
		default=5,
		help="minNeighbors (varsayılan: 5)",
	)
	args.add_argument(
		"--min-size",
		type=int,
		nargs=2,
		default=[60, 60],
		metavar=("W", "H"),
		help="Minimum yüz boyutu WxH (varsayılan: 60 60)",
	)
	return args.parse_args()


def create_cascade() -> cv2.CascadeClassifier:
	# Kaynak dosya (OpenCV paketindeki Haar dosyası)
	source_dir = cv2.data.haarcascades
	source_path = os.path.join(source_dir, "haarcascade_frontalface_default.xml")

	if not os.path.isfile(source_path):
		raise RuntimeError(
			f"Haar dosyası bulunamadı: {source_path}\nOpenCV kurulumunu kontrol edin."
		)

	# 1) Doğrudan yükleme dene (bazı Windows kurulumlarında Unicode yolda başarısız olabilir)
	cascade = cv2.CascadeClassifier(source_path)
	if not cascade.empty():
		return cascade

	# 2) Unicode yol sorunlarına karşı, ASCII güvenli temp klasöre kopyalayıp oradan yükle
	temp_dir = os.path.join(tempfile.gettempdir(), "opencv_haar_data")
	os.makedirs(temp_dir, exist_ok=True)
	dest_path = os.path.join(temp_dir, "haarcascade_frontalface_default.xml")

	try:
		if os.path.abspath(source_path) != os.path.abspath(dest_path):
			shutil.copyfile(source_path, dest_path)
	except Exception as copy_exc:
		raise RuntimeError(
			f"Yüz sınıflandırıcı kopyalanamadı: {copy_exc}"
		) from copy_exc

	cascade = cv2.CascadeClassifier(dest_path)
	if cascade.empty():
		raise RuntimeError(
			f"Yüz sınıflandırıcı yüklenemedi: {dest_path}\n"
			"OpenCV dosyası bozuk olabilir veya erişim izni engellenmiş olabilir."
		)
	return cascade


def open_camera(index: int) -> cv2.VideoCapture:
	# Windows'ta daha hızlı ve stabil açılış için CAP_DSHOW
	cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
	if not cap.isOpened():
		raise RuntimeError(f"Kamera açılamadı (indeks: {index}). Farklı bir indeks deneyin.")
	return cap


def detect_faces(
	gray_image, cascade: cv2.CascadeClassifier, scale: float, neighbors: int, min_size: Tuple[int, int]
):
	return cascade.detectMultiScale(
		gray_image,
		scaleFactor=scale,
		minNeighbors=neighbors,
		minSize=min_size,
	)


def main() -> None:
	args = parse_args()

	try:
		cascade = create_cascade()
	except Exception as exc:
		print(exc)
		sys.exit(1)

	try:
		cap = open_camera(args.camera)
	except Exception as exc:
		print(exc)
		sys.exit(1)

	window_name = "Insan Yüzü Algılama - 'q' ile çıkış"

	while True:
		ret, frame = cap.read()
		if not ret:
			print("Kameradan görüntü alınamadı.")
			break

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		# Kontrastı biraz iyileştirmek için histogram eşitleme
		gray = cv2.equalizeHist(gray)

		faces = detect_faces(
			gray,
			cascade=cascade,
			scale=args.scale,
			neighbors=args.neighbors,
			min_size=tuple(args.min_size),
		)

		for (x, y, w, h) in faces:
			cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

		cv2.putText(
			frame,
			f"Yuz sayisi: {len(faces)}",
			(10, 30),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			(0, 255, 0),
			2,
			cv2.LINE_AA,
		)

		cv2.imshow(window_name, frame)
		key = cv2.waitKey(1) & 0xFF
		if key == ord("q") or key == 27:  # 'q' veya ESC
			break

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()


