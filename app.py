
import streamlit as st
from PIL import Image

from modules.image_operations import (
    convert_to_grayscale,
    apply_mean_filter,
    apply_median_filter,
    apply_gaussian_filter,
    apply_bilateral_filter,
    apply_max_filter,
    apply_min_filter,
    add_salt_and_pepper_noise,
    apply_sobel_edge_detection,
    apply_canny_edge_detection,
    apply_harris_corner_detection,
    apply_dft,
    apply_inverse_dft,
    apply_ideal_low_pass_filter,
    apply_ideal_high_pass_filter,
    apply_motion_blur,
    apply_wiener_restoration,
    apply_otsu_segmentation,
    apply_hough_line_transform
)
st.set_page_config(
    page_title="DIP Virtual Lab",
    page_icon="🖼️",
    layout="wide"
)

st.title("Digital Image Processing Virtual Laboratory")
st.markdown(
    """
    Explore Digital Image Processing algorithms interactively.
    Upload an image, choose an algorithm, and observe how different
    image processing techniques affect the image.
    """
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("🧪 Noise Controls")

    add_noise = st.checkbox(
        "Add salt-and-pepper noise"
    )

    working_image = image

    if add_noise:
        noise_amount = st.slider(
            "Noise amount",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01
        )

        salt_ratio = st.slider(
            "Salt ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1
        )

        working_image = add_salt_and_pepper_noise(
            image,
            noise_amount,
            salt_ratio
        )

        st.info(
            f"""
            Approximately {noise_amount * 100:.0f}% of the image pixels
            have been corrupted.

            Salt pixels: {salt_ratio * 100:.0f}%

            Pepper pixels: {(1 - salt_ratio) * 100:.0f}%
            """
        )

    original_col, processed_col = st.columns(2)

    with original_col:
        if add_noise:
            st.subheader("Noisy Input Image")
        else:
            st.subheader("Original Image")

        st.image(
            working_image,
            use_container_width=True
        )
    st.subheader("⚙️ Processing Controls")
    operation = st.selectbox(
        "Select an operation",
        [
            "Original",
            "Grayscale",
            "Mean Filter",
            "Median Filter",
            "Gaussian Filter",
            "Bilateral Filter",
            "Max Filter",
            "Min Filter",
            "Sobel Edge Detection",
            "Canny Edge Detection",
            "Harris Corner Detection",
            "DFT Magnitude Spectrum",
            "Inverse DFT Reconstruction",
            "Ideal Low-Pass Filter",
            "Ideal High-Pass Filter",
            "Motion Blur",
            "Wiener Filter Restoration",
            "Otsu Segmentation",
            "Hough Line Transform"

        ],
    )

    if operation == "Grayscale":
        processed_image = convert_to_grayscale(working_image)
        with processed_col:
            st.subheader("Grayscale Image")
            st.image(processed_image, use_container_width=True)

        st.info(
            "Grayscale conversion replaces each RGB pixel with one intensity value."
        )

        st.latex(
            r"Y = 0.299R + 0.587G + 0.114B"
        )
    elif operation == "Mean Filter":
        kernel_size = st.slider(
            "Select kernel size",
            min_value=3,
            max_value=9,
            value=3,
            step=2
            )
        processed_image = apply_mean_filter(
            working_image,
            kernel_size
            )
        with processed_col:
            st.subheader("Mean Filtered Image")
            st.image(
                processed_image,
                use_container_width=True
            )
            st.write(
                 """
                 The Mean Filter smooths an image by replacing every pixel
                 with the average value of the surrounding pixels.
                 It reduces random noise but also blurs image details.
                 """
                 )
            st.latex(
                 r"g(x,y)=\frac{1}{mn}\sum_{(s,t)\in S_{xy}}f(s,t)"
                 )
            st.markdown("### 🎯 Applications")
            st.write("""
                     - Noise Reduction
                     - Image Preprocessing
                     - Photography
                     - Computer Vision
                     """)
            st.markdown("### ✅ Advantages")
            st.write("""
                     - Simple
                     - Easy to implement
                     - Removes random noise
                     """
                     )
            st.markdown("### ❌ Disadvantages")
            st.write("""
                     - Blurs edges
                     - Removes fine details
                     """
                     )
            

            pixels = kernel_size * kernel_size
            st.success(f"Kernel Size : {kernel_size} × {kernel_size}")
            st.info(f"Neighbourhood Pixels Used : {pixels}")   
    elif operation == "Median Filter":
        kernel_size = st.slider(
            "Select kernel size",
            min_value=3,
            max_value=9,
            value=3,
            step=2,
            key="median_kernel"
            )
        processed_image = apply_median_filter(
            working_image,
            kernel_size
            )
        with processed_col:
            st.subheader("Median Filtered Image")
            st.image(
            processed_image,
            use_container_width=True
            )
            st.write(
                """
                The Median Filter replaces the center pixel with the
                median value of its neighbourhood instead of the average.
                It is especially useful for removing salt-and-pepper noise.
                """
                )
            st.latex(
                r"g(x,y)=\operatorname{median}\{f(s,t):(s,t)\in S_{xy}\}"
                )
            st.markdown("### 🎯 Applications")
            st.write("""
                    -Salt-and-Pepper Noise Removal
                     - Medical Images
                     - Surveillance Cameras
                     - Preprocessing
                     """
                     )
            st.markdown("### ✅ Advantages")
            st.write(
                """
                - Preserves edges
                - Removes impulse noise
                - Better than Mean Filter for outliers
                """
                )
            st.markdown("### ❌ Disadvantages")
            st.write("""
                     - Slower than Mean Filter
                     -Less effective for Gaussian noise
                     """
                     )     
    elif operation == "Gaussian Filter":
        kernel_size = st.slider(
            "Select kernel size",
            min_value=3,
            max_value=9,
            value=3,
            step=2,
            key="gaussian_kernel"
            )
        sigma = st.slider(
            "Select sigma",
            min_value=0.5,
            max_value=5.0,
            value=1.0,
            step=0.1
            )
        pixels = kernel_size * kernel_size
        st.success(
            f"Kernel Size: {kernel_size} × {kernel_size}"
            )
        st.info(
            f"Neighbourhood Pixels Used: {pixels}"
            )
        processed_image = apply_gaussian_filter(
            working_image,
            kernel_size,
            sigma
            )
        with processed_col:
            st.subheader("Gaussian Filtered Image")
            st.image(
                processed_image,
                use_container_width=True
                )
            st.subheader("📖 Gaussian Filter")
            st.write(
                """
                The Gaussian Filter smooths an image using a weighted
                neighbourhood. Pixels near the center receive more weight,
                while pixels farther from the center receive less weight.
                """
                )
            st.latex(
                r"G(x,y)=\frac{1}{2\pi\sigma^2}"
                r"e^{-\frac{x^2+y^2}{2\sigma^2}}"
                )
            st.markdown("### 🎯 Applications")
            st.write(
                """
                - Gaussian noise reduction
                - Preprocessing before edge detection
                - Photography and image smoothing
                - Computer vision systems
                """
                )
            st.markdown("### ✅ Advantages")
            st.write(
                """
                - Produces natural-looking smoothing
                - Gives more importance to nearby pixels
                - Usually preserves structure better than the Mean Filter
                """
                )
            st.markdown("### ❌ Disadvantages")
            st.write(
                """
                - Still blurs edges
                - Manual implementation can be slow
                - Requires choosing both kernel size and sigma
                """
                )
            
    elif operation == "Bilateral Filter":
        diameter = st.slider(
            "Neighbourhood diameter",
            min_value=3,
            max_value=15,
            value=9,
            step=2
            )
        sigma_color = st.slider(
            "Sigma color",
            min_value=10,
            max_value=200,
            value=75,
            step=5
            )
        sigma_space = st.slider(
            "Sigma space",
            min_value=10,
            max_value=200,
            value=75,
            step=5
            )
        processed_image = apply_bilateral_filter(
            working_image,
            diameter,
            sigma_color,
            sigma_space
            )
        with processed_col:
            st.subheader("Bilateral Filtered Image")
            st.image(
                processed_image,
                use_container_width=True
                )
            st.divider()
            st.subheader("📖 Bilateral Filter")
            st.write(
                """
                The Bilateral Filter smooths similar neighbouring pixels while
                reducing the mixing of pixels across strong edges.
                It considers both the physical distance between pixels and the
                difference between their intensity or colour values.
                """
                )
            st.markdown("### ⚙️ Parameters")
            st.write(
                f"""
                **Neighbourhood diameter:** {diameter}
                **Sigma color:** {sigma_color}
                **Sigma space:** {sigma_space}
       
                 """)
            st.markdown("### Parameter meanings")
            st.write(
                """
                **Neighbourhood diameter** determines the size of the area examin.
                around each pixel.
                **Sigma color** determines how different two pixel colours may be
                while still influencing each other.
                **Sigma space** determines how far away surrounding pixels may be
                while still influencing the center pixel.
                """
                )
            st.markdown("### 🎯 Applications")
            st.write(
                """
                - Edge-preserving image smoothing
                - Portrait and skin smoothing
                - Medical-image preprocessing
                - Noise reduction before segmentation
                - Cartoon-style image effects
                """
                )
            st.markdown("### ✅ Advantages")
            st.write(
                """
                - Preserves edges better than Gaussian filtering
                - Smooths noise in uniform areas
                - Produces visually pleasing results
                """
                )
            st.markdown("### ❌ Disadvantages")
            st.write(
                """
                - Slower than ordinary Gaussian filtering
                - Has three parameters to configure
                - Very high parameter values can create an artificial appearance
                """
            )

    elif operation == "Min Filter":
        kernel_size = st.slider(
            "Select kernel size",
            min_value=3,
            max_value=9,
            value=3,
            step=2,
            key="min_filter_kernel"
            )
        pixels = kernel_size * kernel_size
        st.success(
            f"Kernel Size: {kernel_size} × {kernel_size}"
            )
        st.info(
            f"Neighbourhood Pixels Used: {pixels}"
            )
        processed_image = apply_min_filter(
            working_image,
            kernel_size
            )
        with processed_col:
            st.subheader("Min Filtered Image")
            st.image(
                processed_image,
                use_container_width=True
            )
            st.divider()
            st.subheader("📖 Min Filter")
            st.write(
                """
                The Min Filter replaces each pixel with the minimum intensity
                value found inside its neighbourhood.
                Since it chooses the darkest neighbouring value, dark regions
                become larger and the complete image usually appears darker.
                """
                )
            st.latex(
                r"g(x,y)=\min_{(s,t)\in S_{xy}} f(s,t)"
            )
            st.markdown("### 🎯 Applications")
            st.write(
                """
                - Removing bright salt noise
                - Expanding dark regions
                - Detecting darker structures
                - Image preprocessing
                """
                )
            st.markdown("### ✅ Advantages")
            st.write(
                """
                - Removes isolated bright pixels
                - Simple to understand and implement
                - Useful for dark-object enhancement
                """
                )
            st.markdown("### ❌ Disadvantages")
            st.write(
                """
                - Makes the image darker
                - Can enlarge dark regions excessively
                - May remove small bright details
                """
            )   

    elif operation == "Max Filter":
        kernel_size = st.slider(
            "Select kernel size",
            min_value=3,
            max_value=9,
            value=3,
            step=2,
            key="max_filter_kernel"
            )
        pixels = kernel_size * kernel_size
        st.success(
            f"Kernel Size: {kernel_size} × {kernel_size}"
            )
        st.info(
            f"Neighbourhood Pixels Used: {pixels}"
            )
        processed_image = apply_max_filter(
            working_image,
            kernel_size
            )
        with processed_col:
            st.subheader("Max Filtered Image")
            st.image(
                processed_image,
                use_container_width=True
            )
            st.divider()
            st.subheader("📖 Max Filter")
            st.write(
                """
                The Max Filter replaces each pixel with the maximum intensity
                value found inside its neighbourhood.
                Since it chooses the brightest neighbouring value, bright regions
                become larger and the complete image usually appears brighter.
                """
                )
            st.latex(
                r"g(x,y)=\max_{(s,t)\in S_{xy}} f(s,t)"
                )
            st.markdown("### 🎯 Applications")
            st.write(
                """
                - Removing dark pepper noise
                - Expanding bright regions
                - Enhancing bright objects
                - Image preprocessing
                """
                )
            st.markdown("### ✅ Advantages")
            st.write(
                """
                - Removes isolated dark pixels
                - Expands bright image structures
                - Simple to understand and implement
                """
            )
            st.markdown("### ❌ Disadvantages")
            st.write(
                """
                - Makes the image brighter
                -Can enlarge bright regions excessively
                - May remove small dark details
                """
            ) 
    elif operation == "Sobel Edge Detection":
        processed_image = apply_sobel_edge_detection(
            working_image
        )
        with processed_col:
            st.subheader("Sobel Edge Image")

            st.image(
                processed_image,
                use_container_width=True
            )

            st.write(
                """
                Sobel edge detection measures changes in image intensity
                in the horizontal and vertical directions. Large intensity
                changes indicate possible edges.
                """
            )

            st.latex(
                r"G=\sqrt{G_x^2+G_y^2}"
            )

            st.markdown("### Sobel kernels")

            st.latex(
                r"""
                G_x=
                \begin{bmatrix}
                -1 & 0 & 1\\
                -2 & 0 & 2\\
                -1 & 0 & 1
                \end{bmatrix}
                """
            )

            st.latex(
                r"""
                G_y=
                \begin{bmatrix}
                -1 & -2 & -1\\
                 0 &  0 &  0\\
                 1 &  2 &  1
                \end{bmatrix}
                """
            )      
    elif operation == "Canny Edge Detection":
        lower_threshold = st.slider(
            "Lower threshold",
            min_value=0,
            max_value=255,
            value=100
        )

        upper_threshold = st.slider(
            "Upper threshold",
            min_value=0,
            max_value=255,
            value=200
        )

        if lower_threshold >= upper_threshold:
            st.warning(
                "Lower threshold must be smaller than upper threshold."
            )
        else:
            processed_image = apply_canny_edge_detection(
                working_image,
                lower_threshold,
                upper_threshold
            )

            with processed_col:
                st.subheader("Canny Edge Image")

                st.image(
                    processed_image,
                    use_container_width=True
                )

                st.write(
                    """
                    Canny edge detection first smooths the image, then calculates
                    gradients, removes weak non-edge responses, and finally uses
                    two thresholds to identify strong and connected weak edges.
                    """
                )

                st.markdown("### Threshold meaning")

                st.write(
                    """
                    **Upper threshold:** Pixels above this value are treated as
                    strong edges.

                    **Lower threshold:** Pixels below this value are rejected.

                    Pixels between both thresholds are kept only when connected
                    to strong edges.
                    """
                )

    elif operation == "Harris Corner Detection":

        block_size = st.slider(
        "Block Size",
        2,
        10,
        2
    )

        ksize = st.slider(
        "Sobel Kernel Size",
        3,
        7,
        3,
        step=2
    )

        k = st.slider(
        "Harris Constant (k)",
        0.02,
        0.10,
        0.04,
        step=0.01
    )

        processed_image = apply_harris_corner_detection(
        working_image,
        block_size,
        ksize,
        k
    )

        with processed_col:

            st.subheader("Harris Corner Detection")

            st.image(
                processed_image,
                use_container_width=True
            )

            st.markdown("### Formula")

            st.latex(
                r"R = det(M)-k(trace(M))^2"
            )

            st.latex(
                r"M=\sum w(x,y)\begin{bmatrix}I_x^2&I_xI_y\\I_xI_y&I_y^2\end{bmatrix}"
            )

            st.markdown("### Interpretation")

            st.write("""
                     **R > 0** → Corner
                     **R < 0** → Edge
                     **R ≈ 0** → Flat Region
                     """)

            st.markdown("### Applications")

            st.write("""
                     - Image Stitching
                     - Panorama Creation
                     - Object Tracking
                     - Feature Detection
                     - SLAM
                     """)

    elif operation == "DFT Magnitude Spectrum":
        processed_image = apply_dft(working_image)

        with processed_col:
            st.subheader("DFT Magnitude Spectrum")
            st.image(processed_image, use_container_width=True)
            st.write(
                """
                The Discrete Fourier Transform converts the image from the
                spatial domain into the frequency domain.

                Bright regions represent frequency components with greater
                magnitude. After shifting, low-frequency components appear
                near the centre, while high-frequency components appear
                farther from the centre.
                """
            )
            st.markdown("### DFT formula")
            st.latex(
                r"""
                F(u,v)=
                \sum_{x=0}^{M-1}
                \sum_{y=0}^{N-1}
                f(x,y)
                e^{-j2\pi
                \left(
                \frac{ux}{M}+
                \frac{vy}{N}
                \right)}
                """
            )
            st.markdown("### Magnitude spectrum")
            st.latex(
                r"S(u,v)=20\log\left(1+\left|F(u,v)\right|\right)"
            )

    elif operation == "Inverse DFT Reconstruction":
        processed_image = apply_inverse_dft(working_image)

        with processed_col:
            st.subheader("Inverse DFT Reconstructed Image")
            st.image(processed_image, use_container_width=True)
            st.write(
                """
                The image is first converted from the spatial domain into
                the frequency domain using the DFT.

                The inverse DFT then converts the frequency-domain data
                back into the spatial domain.
                """
            )
            st.markdown("### Inverse DFT formula")
            st.latex(
                r"""
                f(x,y)=\frac{1}{MN}
                \sum_{u=0}^{M-1}
                \sum_{v=0}^{N-1}
                F(u,v)
                e^{j2\pi
                \left(
                \frac{ux}{M}+
                \frac{vy}{N}
                \right)}
                """
            )
            st.success(
                """
                Because no frequency components were removed, the reconstructed
                image should be almost identical to the grayscale original.
                """
            )

    elif operation == "Ideal Low-Pass Filter":
        cutoff_percentage = st.slider(
            "Cutoff radius (%)",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            key="ideal_low_pass_cutoff"
        )
        maximum_radius = max(
            1,
            min(working_image.width, working_image.height) // 2
        )
        cutoff_radius = max(
            1,
            int(maximum_radius * cutoff_percentage / 100)
        )
        processed_image = apply_ideal_low_pass_filter(
            working_image,
            cutoff_radius
        )

        with processed_col:
            st.subheader("Ideal Low-Pass Filtered Image")
            st.image(processed_image, use_container_width=True)
            st.write(
                """
                The Ideal Low-Pass Filter keeps the low-frequency components
                near the centre of the shifted DFT and completely removes
                frequencies outside the selected cutoff radius.

                Removing high-frequency components reduces edges and fine
                details, so the reconstructed image becomes smoother or blurred.
                """
            )
            st.markdown("### Transfer function")
            st.latex(
                r"""
                H(u,v)=
                \begin{cases}
                1, & D(u,v)\leq D_0\\
                0, & D(u,v)>D_0
                \end{cases}
                """
            )
            st.write(
                f"""
                **Cutoff percentage:** {cutoff_percentage}%

                **Calculated cutoff radius D₀:** {cutoff_radius} pixels

                A smaller cutoff keeps fewer frequencies and causes stronger blur.

                A larger cutoff keeps more high-frequency detail and produces
                an image closer to the original.
                """
            )

    elif operation == "Ideal High-Pass Filter":
        cutoff_percentage = st.slider(
            "Cutoff radius (%)",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            key="ideal_high_pass_cutoff"
        )
        maximum_radius = max(
            1,
            min(working_image.width, working_image.height) // 2
        )
        cutoff_radius = max(
            1,
            int(maximum_radius * cutoff_percentage / 100)
        )
        processed_image = apply_ideal_high_pass_filter(
            working_image,
            cutoff_radius
        )

        with processed_col:
            st.subheader("Ideal High-Pass Filtered Image")
            st.image(processed_image, use_container_width=True)
            st.write(
                """
                The Ideal High-Pass Filter removes low-frequency components
                near the centre of the frequency spectrum and retains
                high-frequency components farther from the centre.

                High frequencies represent edges, fine details, texture,
                and sometimes noise.
                """
            )
            st.markdown("### Transfer function")
            st.latex(
                r"""
                H(u,v)=
                \begin{cases}
                0, & D(u,v)\leq D_0\\
                1, & D(u,v)>D_0
                \end{cases}
                """
            )
            st.write(
                f"""
                **Cutoff percentage:** {cutoff_percentage}%

                **Calculated cutoff radius:** {cutoff_radius} pixels

                A smaller cutoff removes only a small low-frequency region.

                A larger cutoff removes more smooth image information and
                retains mainly strong edges and fine details.
                """
            )

    elif operation == "Motion Blur":
        maximum_blur_length = max(
            3,
            min(51, min(working_image.width, working_image.height)),
        )
        if maximum_blur_length % 2 == 0:
            maximum_blur_length -= 1

        kernel_size = st.slider(
            "Blur length",
            min_value=3,
            max_value=maximum_blur_length,
            value=min(15, maximum_blur_length),
            step=2,
            key="motion_blur_length"
        )

        angle = st.slider(
            "Motion angle",
            min_value=0,
            max_value=180,
            value=0,
            step=5,
            key="motion_blur_angle"
        )

        processed_image = apply_motion_blur(
            working_image,
            kernel_size,
            angle
        )

        with processed_col:
            st.subheader("Motion Blurred Image")
            st.image(processed_image, use_container_width=True)
            st.write(
                """
                Motion blur occurs when the camera or object moves during
                image capture. The Point Spread Function spreads each pixel
                along the selected motion direction.
                """
            )
            st.markdown("### Parameters")
            st.write(
                f"""
                **Blur length:** {kernel_size} pixels

                **Motion angle:** {angle} degrees
                """
            )
            st.markdown("### Image degradation model")
            st.latex(r"g(x,y)=h(x,y)*f(x,y)+\eta(x,y)")
            st.write(
                """
                Here, f(x,y) is the original image, h(x,y) is the
                Point Spread Function, g(x,y) is the degraded image,
                and η(x,y) represents noise.
                """
            )

    elif operation == "Wiener Filter Restoration":
        maximum_blur_length = max(
            3,
            min(51, min(working_image.width, working_image.height)),
        )
        if maximum_blur_length % 2 == 0:
            maximum_blur_length -= 1

        blur_length = st.slider(
            "Motion blur length",
            min_value=3,
            max_value=maximum_blur_length,
            value=min(15, maximum_blur_length),
            step=2,
            key="wiener_blur_length"
        )

        blur_angle = st.slider(
            "Motion blur angle",
            min_value=0,
            max_value=180,
            value=0,
            step=5,
            key="wiener_blur_angle"
        )

        noise_to_signal_ratio = st.slider(
            "Noise-to-signal ratio (K)",
            min_value=0.001,
            max_value=0.100,
            value=0.010,
            step=0.001,
            format="%.3f",
            key="wiener_k"
        )

        blurred_image, restored_image = apply_wiener_restoration(
            working_image,
            blur_length,
            blur_angle,
            noise_to_signal_ratio
        )

        with processed_col:
            st.subheader("Wiener Restored Image")

            st.image(
                restored_image,
                use_container_width=True
            )

        st.subheader("Degraded Image Used for Restoration")

        st.image(
            blurred_image,
            use_container_width=True
        )

        st.write(
            """
            The image is first degraded using a motion-blur Point Spread
            Function. The Wiener Filter then estimates the original image
            while balancing blur removal against noise amplification.
            """
        )

        st.markdown("### Wiener filter")

        st.latex(
            r"""
            W(u,v)=
            \frac{H^*(u,v)}
            {|H(u,v)|^2+K}
            """
        )

        st.latex(
            r"""
            \hat{F}(u,v)=W(u,v)G(u,v)
            """
        )

        st.markdown("### Symbols")

        st.write(
            """
            - **G(u,v):** degraded image in the frequency domain
            - **H(u,v):** degradation function or motion-blur PSF
            - **H*(u,v):** complex conjugate of the degradation function
            - **K:** estimated noise-to-signal ratio
            - **F-hat(u,v):** estimated restored image
            """
        )

        st.markdown("### Parameter behaviour")

        st.write(
            f"""
            **Blur length:** {blur_length} pixels

            **Blur angle:** {blur_angle} degrees

            **Noise-to-signal ratio K:** {noise_to_signal_ratio:.3f}

            A very small K performs aggressive restoration but may amplify
            noise and ringing.

            A larger K suppresses instability and noise, but may leave more
            blur in the restored image.
            """
        )

    elif operation == "Otsu Segmentation":
        segmented_image, threshold_value = apply_otsu_segmentation(
            working_image
        )

        with processed_col:
            st.subheader("Otsu Segmented Image")

            st.image(
                segmented_image,
                use_container_width=True
            )

            st.write(
                """
                Otsu's method automatically selects a threshold that separates
                the grayscale image into two classes: foreground and background.
                """
            )

            st.markdown("### Selected threshold")

            st.success(
                f"Otsu threshold value: {threshold_value:.0f}"
            )

            st.markdown("### Principle")

            st.write(
                """
                Otsu's method tests possible threshold values and selects the one
                that minimises the variance within the two classes.

                It works best when the image histogram has two clearly separated
                groups of pixel intensities.
                """
            )

            st.markdown("### Formula")

            st.latex(
                r"""
                \sigma_w^2(t)
                =
                \omega_0(t)\sigma_0^2(t)
                +
                \omega_1(t)\sigma_1^2(t)
                """
            )

            st.write(
                """
                The selected threshold t is the value that minimises the
                within-class variance.
                """
            )

            st.markdown("### Applications")

            st.write(
                """
                - Foreground-background separation
                - Document binarisation
                - Medical-image segmentation
                - Object extraction
                """
            )

    elif operation == "Hough Line Transform":

        threshold = st.slider(
            "Detection Threshold",
            20,
            200,
            100
        )

        processed_image = apply_hough_line_transform(
            working_image,
            threshold
        )

        with processed_col:

            st.subheader(
                "Hough Line Detection"
            )

            st.image(
                processed_image,
                use_container_width=True
            )

            st.write(
                """
                The Hough Transform detects straight
                lines in an image.

                It first detects edges using the
                Canny edge detector and then searches
                for lines in Hough space.
                """
            )

            st.markdown(
                "### Formula"
            )

            st.latex(
                r"\rho=x\cos\theta+y\sin\theta"
            )

            st.write(
                """
                Every image point votes for possible
                lines in parameter space.

                Peaks correspond to detected lines.
                """
            )

            st.markdown(
                "### Applications"
            )

            st.write(
                """
                • Lane Detections

                • Road Detection

                • Building Detection

                • Document Analysis

                • Industrial Inspection
                """
            )

    else:
        with processed_col:
            st.subheader("Processed Image")
            st.image(working_image, use_container_width=True)


