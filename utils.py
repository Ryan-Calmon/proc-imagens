import numpy as np
import cv2
import matplotlib.pyplot as plt

def grayscale(img):
    """
    Converte p escala de cinza.
    """
    greyscale_image = np.zeros((np.size(img, 0), np.size(img, 1), 1), dtype=np.uint8)
    gray_image = np.dot(img[..., :3], [0.3333, 0.3333, 0.3333])
    return gray_image.astype(np.uint8)

def extract_channel(img, ch):
    """
    Extrai o canal da imagem.
    """
    t = np.zeros(np.shape(img), dtype=np.uint8)
    t[:,:,ch] = img[:,:,ch]
    return t

    return extracted_channel

def histogram(data_input, title):
    """
    Exibe o histograma da imagem.
    """
    data = np.bincount(data_input.flatten(), minlength=256)
    labels = np.linspace(0, 255, 256)
    plt.title(title)
    plt.xlabel("Valor")
    plt.ylabel("Contagem")
    plt.bar(np.arange(256), data)
    plt.show()
    return data

def remove_part_grayscale(img, value, side):
    """
    Remove parte da imagem em escala de cinza no valor especificado.
    """
    new_img = img.copy()
    mask = img < value if side == "black" else img > value
    new_img[mask] = 255
    new_img[~mask] = 0
    return new_img

def remove_range_grayscale(img, value_left, value_right):
    """
    Remove intervalo de valores em escala de cinza.
    """
    new_img = img.copy()
    mask = (img < value_left) | (img > value_right)
    new_img[mask] = 255
    return new_img

def tone_curve(img, contrast=1.0, brightness=0.0):
    """
    Aplica a curva de tom na imagem e ajusta contraste e brilho.
    """
    normalized = img.astype(float)
    normalized = np.multiply(normalized, contrast) + brightness
    return np.clip(normalized, 0, 255).astype(np.uint8)

def tone_curve_parabolic(img):
    """
    Aplica curva parabólica na imagem.
    """
    normalized = img.astype(float) / 255
    return np.clip(np.power(normalized, 2) * 255, 0, 255).astype(np.uint8)

def tone_curve_negative(img):
    """
    Cria o efeito negativo da imagem.
    """
    return 255 - img

def plot_tone_curve(contrast=1, brightness=0.0, title="Curva de Tom"):
    """
    Exibe o gráfico de uma curva de tom, permitindo ajustes de contraste e brilho.
    """
    x = np.linspace(0, 255, 256)
    plt.title(title)
    if brightness == 1:
        plt.plot(x, ((x / 255) ** 2) * 255)
    elif brightness == 2:
        plt.plot(x, 255 - x)
    else:
        plt.plot(x, x * contrast + brightness)
    plt.xlabel('Intensidade de Entrada')
    plt.ylabel('Intensidade de Saída')
    plt.show()

def histogram_expansion(img, r1, r2):
    """
    Expande o histograma da imagem, ajustando o contraste.
    """
    r1, r2 = r1 / 255, r2 / 255
    new_img = img.astype(float) / 255

    mask_below = new_img <= r1
    mask_above = new_img >= r2
    mask_between = ~(mask_below | mask_above)

    result = np.zeros_like(new_img)
    result[mask_below] = 0
    result[mask_above] = 1
    result[mask_between] = (new_img[mask_between] - r1) / (r2 - r1)

    return (result * 255).astype(np.uint8)

def equalize_histogram(img):
    """
    Equaliza o histograma da imagem.
    """
    histogram = np.bincount(img.flatten(), minlength=256)
    cdf = np.cumsum(histogram) / img.size
    lookup_table = np.floor(255 * cdf).astype(np.uint8)
    plt.title("Histograma Acumulado")
    plt.xlabel("Valor")
    plt.ylabel("Contagem Normalizada Acumulada")
    plt.bar(np.arange(256), cdf)
    plt.show()
    return lookup_table

def equalize_img(img, new_histogram):
    """
    Equaliza a imagem usando um novo histograma.
    """
    return new_histogram[img]

def unormalize_histogram(normalized_histogram):
    """
    Desnormaliza histograma.
    """
    cdf = np.cumsum(normalized_histogram)
    return np.floor(255 * cdf).astype(np.uint8)

def direct_histogram_map(specified_histogram, normalized_histogram):
    """
    Mapeia diretamente um histograma para outro.
    """
    new_histogram = np.zeros(256)
    for i in range(256):
        diff = np.abs(specified_histogram - normalized_histogram[i])
        new_histogram[i] = np.argmin(diff)
    return new_histogram

def create_emphasis_histogram():
    """
    Cria um histograma com ênfase em uma faixa de valores.
    """
    histogram = np.zeros(256)
    for i in range(256):
        histogram[i] = 10
        if 100 < i < 175:
            histogram[i] = 50 + i
    return histogram / np.sum(histogram)

def erode_black_objects(img, kernel_size=(5, 5), iterations=1):
    """
    Aplica erosão morfológica em objetos pretos na imagem.
    """
    inverted_img = cv2.bitwise_not(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    eroded_img = cv2.erode(inverted_img, kernel, iterations=iterations)
    return cv2.bitwise_not(eroded_img)

def dilate_black_objects(img, kernel_size=(7, 7), iterations=3):
    """
    Aplica dilatação morfológica em objetos pretos na imagem.
    """
    inverted_img = cv2.bitwise_not(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    dilated_img = cv2.dilate(inverted_img, kernel, iterations=iterations)
    return cv2.bitwise_not(dilated_img)
