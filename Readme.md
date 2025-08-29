### Mammogram Image Classification for Breast Cancer Detection 

This repository contains a deep learning project focused on the multi-class classification of mammogram images to detect breast cancer. The project explores two distinct approaches using the Mammographic Image Analysis Society (MIAS) dataset: a custom Convolutional Neural Network (CNN) from scratch and a more advanced transfer learning approach with feature fusion.

📂 Dataset

The project utilizes the MIAS dataset, a well-known resource for mammography research.
- Total Images: 322
- Image Format: 1024 x 1024 pixels, grayscale. Each image is centered in the image matrix.
- Metadata: The mias_info.csv file provides critical metadata, including:
   - REFNUM: A unique ID for each mammogram.
   - CLASS: Describes the type of abnormality (e.g., CALC for calcification).
   - SEVERITY: The clinical diagnosis, which is the primary target for this classification task:
Normal (NORM), Benign (B), Malignant (M)
   - X, Y, RADIUS: Coordinates and size of the abnormality's bounding circle, used for extracting the Region of Interest (ROI).

🛠️ Methodology and Workflow

The project follows a standard deep learning workflow, as depicted in the diagram. 
![alt text](image.png). 

### Data Preprocessing (Common to both approaches)
- Labeling: The raw data is processed to create a definitive label for each image, prioritizing Malignant in cases with multiple findings.

- Data Splitting: The dataset is split into training (80%) and validation (20%) sets before any image processing or augmentation to prevent data leakage.

- Image Processing:

- ROI Extraction: The code uses the provided X, Y, and RADIUS coordinates to crop the Region of Interest (ROI) for images with abnormalities, helping the model focus on the relevant area. For images without specified abnormalities, the entire image is used.

- Resizing: All images are resized to 224x224 pixels to fit model input requirements.

- Data Augmentation: To combat the small dataset size and class imbalance, various augmentation techniques are applied to the training set images with abnormalities (Benign and Malignant) to create more training examples. These include rotations, affine transformations, and brightness adjustments.

- Class Imbalance Handling: Class weights are calculated and used during training to give more importance to the less frequent Benign and Malignant classes, improving their detection.

# Approach 1: Custom CNN from Scratch
This approach builds a simple, custom CNN model tailored for the task.

### Model Architecture
The custom CNN is a sequential model consisting of:

- Three convolutional blocks, each with a Conv2D layer, ReLU activation, and a MaxPooling2D layer.

- A Flatten layer to convert the feature maps into a 1D vector.

- Two fully connected Dense layers with ReLU activation and Dropout for regularization.

- A final Dense layer with softmax activation for the three output classes.

### Training and Evaluation
- Optimizer: Adam

- Loss Function: categorical_crossentropy

- Epochs: 20

- Evaluation: The model's performance is evaluated using accuracy, a classification report, and a confusion matrix on the validation set.

# Approach 2: Transfer Learning with Feature Fusion 
This more advanced approach uses pre-trained models to overcome the limitations of a small dataset. The idea comes from the paper https://link.springer.com/article/10.1007/s44196-024-00593-7

### Model Architecture
This approach leverages the power of pre-trained models and a feature fusion strategy.

- Image Preprocessing: Images are preprocessed with Contrast-Limited Adaptive Histogram Equalization (CLAHE) to enhance contrast. The grayscale images are then converted to a 3-channel format by repeating the single channel.

- Feature Extraction: The convolutional bases of four state-of-the-art models are used as feature extractors. The models, pre-trained on the ImageNet dataset, are: VGG16, VGG19, ResNet50, DenseNet121

- Feature Fusion: The high-level features extracted from each of the four models are concatenated into a single, comprehensive feature vector.

- Fusion Model: A small, custom classification model is built on top of the fused features. This model includes a dense layer, BatchNormalization, and Dropout before the final classification layer.

### Training and Evaluation
- Optimizer: Adam with a low learning rate (0.0001) to prevent drastic changes to the pre-trained features.

- Loss Function: categorical_crossentropy

- Epochs: 20, with Early Stopping to prevent overfitting.

- Evaluation: In addition to accuracy and a classification report, the model is also evaluated using a ROC-AUC score, which is a more robust metric for multi-class imbalanced classification.

### Results and Conclusion
While the custom CNN provides a solid baseline, it may suffer from overfitting due to the small dataset size. The transfer learning with feature fusion approach is expected to yield superior performance because it leverages knowledge learned from vast datasets, allowing the model to generalize better. This technique is a powerful solution for medical imaging tasks where data is often scarce. The detailed evaluation metrics for both approaches, including confusion matrices and accuracy/loss curves, help to fully understand the strengths and weaknesses of each methodology.
