import cv2
import numpy as np
from PIL import Image


def convert_to_grayscale(image):
    image_array = np.array(image)

    grayscale = (
        0.299 * image_array[:, :, 0]
        + 0.587 * image_array[:, :, 1]
        + 0.114 * image_array[:, :, 2]
    ).astype(np.uint8)
    return Image.fromarray(grayscale)


def apply_dft(image):
    """Return a centered, log-scaled DFT magnitude spectrum."""
    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    frequency_spectrum = np.fft.fftshift(np.fft.fft2(grayscale))

    # log1p keeps zero-magnitude frequencies finite.
    magnitude = np.log1p(np.abs(frequency_spectrum))
    minimum = float(magnitude.min())
    maximum = float(magnitude.max())

    if maximum > minimum:
        magnitude = (magnitude - minimum) * (255.0 / (maximum - minimum))
    else:
        magnitude = np.zeros_like(magnitude)

    return Image.fromarray(magnitude.astype(np.uint8))


def apply_inverse_dft(image):
    """Reconstruct a grayscale image from its complex DFT coefficients."""
    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    frequency_spectrum = np.fft.fftshift(np.fft.fft2(grayscale))

    spatial_image = np.fft.ifft2(np.fft.ifftshift(frequency_spectrum))
    reconstructed = np.clip(
        np.rint(np.real(spatial_image)),
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(reconstructed)


def apply_ideal_low_pass_filter(image, cutoff_radius=30):
    """Suppress frequencies outside a centered circular cutoff."""
    if cutoff_radius <= 0:
        raise ValueError("cutoff_radius must be greater than zero")

    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = grayscale.shape

    frequency_spectrum = np.fft.fftshift(np.fft.fft2(grayscale))

    rows, columns = np.ogrid[:height, :width]
    center_row = height // 2
    center_column = width // 2
    distance_squared = (
        (rows - center_row) ** 2
        + (columns - center_column) ** 2
    )
    frequency_mask = distance_squared <= cutoff_radius**2

    filtered_spectrum = frequency_spectrum * frequency_mask
    spatial_image = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    filtered_image = np.clip(
        np.rint(np.real(spatial_image)),
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(filtered_image)


def apply_ideal_high_pass_filter(image, cutoff_radius=30):
    """Suppress frequencies inside a centered circular cutoff."""
    if cutoff_radius <= 0:
        raise ValueError("cutoff_radius must be greater than zero")

    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = grayscale.shape

    frequency_spectrum = np.fft.fftshift(np.fft.fft2(grayscale))

    rows, columns = np.ogrid[:height, :width]
    center_row = height // 2
    center_column = width // 2
    distance_squared = (
        (rows - center_row) ** 2
        + (columns - center_column) ** 2
    )
    frequency_mask = distance_squared > cutoff_radius**2

    filtered_spectrum = frequency_spectrum * frequency_mask
    spatial_image = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    magnitude = np.abs(spatial_image)
    maximum = float(magnitude.max())

    if maximum > np.finfo(np.float32).eps:
        magnitude *= 255.0 / maximum
    else:
        magnitude = np.zeros_like(magnitude)

    return Image.fromarray(
        np.clip(np.rint(magnitude), 0, 255).astype(np.uint8)
    )


def _create_motion_psf(kernel_size, angle):
    """Create a normalized, centered line-spread function."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer of at least 3")

    psf = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    radius = center
    angle_radians = np.deg2rad(angle)
    offset_x = radius * np.cos(angle_radians)
    offset_y = radius * np.sin(angle_radians)

    start = (
        int(round(center - offset_x)),
        int(round(center - offset_y)),
    )
    end = (
        int(round(center + offset_x)),
        int(round(center + offset_y)),
    )
    cv2.line(psf, start, end, 1.0, 1, lineType=cv2.LINE_AA)

    total = float(psf.sum())
    if total <= 0:
        raise ValueError("motion PSF could not be created")

    return psf / total


def _psf_to_otf(psf, image_shape):
    """Convert a centered spatial PSF to an aligned frequency response."""
    height, width = image_shape
    kernel_height, kernel_width = psf.shape
    if kernel_height > height or kernel_width > width:
        raise ValueError("motion blur length must not exceed image dimensions")

    padded = np.zeros((height, width), dtype=np.float32)
    padded[:kernel_height, :kernel_width] = psf
    padded = np.roll(padded, -(kernel_height // 2), axis=0)
    padded = np.roll(padded, -(kernel_width // 2), axis=1)
    return np.fft.fft2(padded)


def apply_motion_blur(image, kernel_size=15, angle=0):
    """Apply linear motion blur at the requested angle."""
    psf = _create_motion_psf(kernel_size, angle)
    image_array = np.asarray(image.convert("RGB"))
    blurred = cv2.filter2D(
        image_array,
        -1,
        psf,
        borderType=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(blurred)


def apply_wiener_restoration(
    image,
    blur_length=15,
    blur_angle=0,
    noise_to_signal_ratio=0.01,
):
    """Degrade an image with motion blur and restore it using Wiener filtering."""
    if noise_to_signal_ratio <= 0:
        raise ValueError("noise_to_signal_ratio must be greater than zero")

    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    psf = _create_motion_psf(blur_length, blur_angle)
    transfer_function = _psf_to_otf(psf, grayscale.shape)

    original_spectrum = np.fft.fft2(grayscale)
    degraded_spectrum = original_spectrum * transfer_function
    degraded = np.real(np.fft.ifft2(degraded_spectrum))

    wiener_filter = np.conj(transfer_function) / (
        np.abs(transfer_function) ** 2 + noise_to_signal_ratio
    )
    restored = np.real(
        np.fft.ifft2(wiener_filter * degraded_spectrum)
    )

    degraded_image = np.clip(
        np.rint(degraded),
        0,
        255,
    ).astype(np.uint8)
    restored_image = np.clip(
        np.rint(restored),
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(degraded_image), Image.fromarray(restored_image)


def apply_otsu_segmentation(image):
    """Segment a grayscale image using Otsu's automatic threshold."""
    grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
    threshold_value, segmented = cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return Image.fromarray(segmented), float(threshold_value)


def apply_hough_line_transform(image, threshold=100):
    """Detect straight lines with the standard Hough transform."""
    if threshold <= 0:
        raise ValueError("threshold must be greater than zero")

    image_array = np.asarray(image.convert("RGB")).copy()
    grayscale = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grayscale, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=threshold,
    )

    if lines is not None:
        line_length = 2 * max(image_array.shape[:2])
        for rho, theta in lines[:, 0]:
            cosine = np.cos(theta)
            sine = np.sin(theta)
            center_x = cosine * rho
            center_y = sine * rho
            point_1 = (
                int(round(center_x + line_length * -sine)),
                int(round(center_y + line_length * cosine)),
            )
            point_2 = (
                int(round(center_x - line_length * -sine)),
                int(round(center_y - line_length * cosine)),
            )
            cv2.line(
                image_array,
                point_1,
                point_2,
                (255, 0, 0),
                2,
                lineType=cv2.LINE_AA,
            )

    return Image.fromarray(image_array)


def apply_mean_filter(image, kernel_size=3):
    image_array = np.array(image)
    filtered_image = cv2.blur(
        image_array,
        (kernel_size, kernel_size),
        borderType=cv2.BORDER_REPLICATE
    )

    return Image.fromarray(filtered_image)


def apply_median_filter(image, kernel_size=3):
    image_array = np.array(image)
    filtered_image = cv2.medianBlur(image_array, kernel_size)

    return Image.fromarray(filtered_image)


def create_gaussian_kernel(kernel_size=3, sigma=1.0):
    coordinates = np.arange(
        -(kernel_size // 2),
        kernel_size // 2 + 1
    )

    x, y = np.meshgrid(coordinates, coordinates)

    kernel = np.exp(
        -(x**2 + y**2) / (2 * sigma**2)
    )

    kernel = kernel / np.sum(kernel)

    return kernel


def apply_gaussian_filter(image, kernel_size=3, sigma=1.0):
    image_array = np.array(image)
    filtered_image = cv2.GaussianBlur(
        image_array,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE
    )

    return Image.fromarray(filtered_image)


def apply_bilateral_filter(
    image,
    diameter=9,
    sigma_color=75,
    sigma_space=75,
):
    image_array = np.array(image)

    filtered_image = cv2.bilateralFilter(
        image_array,
        diameter,
        sigma_color,
        sigma_space
    )

    return Image.fromarray(filtered_image)


def apply_min_filter(image, kernel_size=3):
    image_array = np.array(image)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    filtered_image = cv2.erode(
        image_array,
        kernel,
        iterations=1
    )

    return Image.fromarray(filtered_image)


def apply_max_filter(image, kernel_size=3):
    image_array = np.array(image)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    filtered_image = cv2.dilate(
        image_array,
        kernel,
        iterations=1
    )

    return Image.fromarray(filtered_image)


def add_salt_and_pepper_noise(
    image,
    noise_amount=0.05,
    salt_ratio=0.5,
    seed=42,
):
    image_array = np.array(image).copy()

    height, width = image_array.shape[:2]
    total_pixels = height * width

    noisy_pixel_count = int(total_pixels * noise_amount)
    salt_pixel_count = int(noisy_pixel_count * salt_ratio)
    pepper_pixel_count = noisy_pixel_count - salt_pixel_count

    random_generator = np.random.default_rng(seed)

    # Choose unique pixels so the requested percentage is actually changed.
    noisy_indices = random_generator.choice(
        total_pixels,
        size=noisy_pixel_count,
        replace=False
    )
    noisy_rows, noisy_columns = np.unravel_index(
        noisy_indices,
        (height, width)
    )
    salt_rows = noisy_rows[:salt_pixel_count]
    salt_columns = noisy_columns[:salt_pixel_count]
    pepper_rows = noisy_rows[salt_pixel_count:]
    pepper_columns = noisy_columns[salt_pixel_count:]

    image_array[salt_rows, salt_columns] = [255, 255, 255]
    image_array[pepper_rows, pepper_columns] = [0, 0, 0]

    return Image.fromarray(image_array)


def apply_sobel_edge_detection(image):
    image_array = np.array(image)

    grayscale = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    gradient_x = cv2.Sobel(
        grayscale,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        grayscale,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    gradient_magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    gradient_magnitude = cv2.normalize(
        gradient_magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    gradient_magnitude = gradient_magnitude.astype(
        np.uint8
    )

    return Image.fromarray(gradient_magnitude)

def apply_canny_edge_detection(
    image,
    lower_threshold=100,
    upper_threshold=200,
):
    image_array = np.array(image)

    grayscale = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    blurred_image = cv2.GaussianBlur(
        grayscale,
        (5, 5),
        1.4
    )

    edge_image = cv2.Canny(
        blurred_image,
        lower_threshold,
        upper_threshold
    )

    return Image.fromarray(edge_image)


def apply_harris_corner_detection(
    image,
    block_size=2,
    aperture_size=3,
    k=0.04,
    threshold=0.01,
):
    """Detect Harris corners and mark each distinct response in red."""
    image_array = np.array(image).copy()
    grayscale = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    grayscale = np.float32(grayscale)

    response = cv2.cornerHarris(
        grayscale,
        blockSize=block_size,
        ksize=aperture_size,
        k=k,
    )
    response = cv2.dilate(response, None)

    maximum_response = response.max()
    if maximum_response <= 0:
        return Image.fromarray(image_array)

    corner_mask = np.uint8(response > threshold * maximum_response)
    component_count, _, _, centroids = cv2.connectedComponentsWithStats(
        corner_mask,
    )

    for center_x, center_y in centroids[1:component_count]:
        cv2.circle(
            image_array,
            (int(round(center_x)), int(round(center_y))),
            4,
            (255, 0, 0),
            2,
        )

    return Image.fromarray(image_array)
