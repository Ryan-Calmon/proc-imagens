import cv2
import utils

# Carregar a imagem
img = cv2.imread("image.png")

# Converter para escala de cinza
img_gray = utils.grayscale(img)
cv2.imshow("Imagem em Cinza", img_gray)

# Exibir histograma da imagem em escala de cinza
utils.histogram(img_gray, "Histograma das Moedas")

# Remover áreas específicas em escala de cinza (parte branca)
img_filtered = utils.remove_part_grayscale(img_gray, 250, "white")
cv2.imshow("Imagem P&B Filtrada", img_filtered)

# Aplicar erosão e dilatação
erosion = utils.erode_black_objects(img_filtered, kernel_size=(7, 7), iterations=3)
cv2.imshow("Imagem Erosada", erosion)

dilation = utils.dilate_black_objects(img_filtered, kernel_size=(7, 7), iterations=3)
cv2.imshow("Imagem Dilatada", dilation)

cv2.waitKey(0)

#img = cv2.imread('house.jpg')
#img = utils.grayscale(img)

#red_channel = utils.extract_channel(img, 2)
#green_channel = utils.extract_channel(img, 1)
#blue_channel = utils.extract_channel(img, 0)

# utils.histogram(img, "Greyscale Histogram")
# utils.histogram(red_channel[:,:,2], "Red channel histogram")
# utils.histogram(blue_channel[:,:,1], "Blue channel histogram")
# utils.histogram(green_channel[:,:,0], "Green channel histogram")

# cv2.imshow("Image", img)
# cv2.imshow("Red channel", red_channel)
# cv2.imshow("Green channel", green_channel)
# cv2.imshow("Blue channel", blue_channel)
# cv2.imshow("Greyscale", greyscale)

# parabolica = utils.tone_curve_parabolic(img)
# cv2.imshow("Parabolica", parabolica)
# utils.histogram(parabolica, "Parabolica")
# utils.plot_tone_curve(brightness=1)
# negativo = utils.tone_curve_negative(img)
# cv2.imshow("Negativo", negativo)
# utils.histogram(negativo, "Negativo")
# utils.plot_tone_curve(brightness=2)
#histogram = utils.histogram(img6, "Original")

#equalized_histogram = utils.equalize_histogram(img6)

#specified_histogram = utils.unormalize_histogram(emphasis_histogram)
#utils.histogram(img2, "Arroz e Feijão")
#img2_tone_curve = utils.tone_curve(img2, 1.5)
#utils.histogram(img2_tone_curve, "Arroz e feijão contraste alto")