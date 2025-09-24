## AI for Agriculture: Cassava Leaf Disease Classification
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white)

This project addresses the challenge of identifying diseases in cassava plants, a staple crop in Uganda, using deep learning. By building and training a Convolutional Neural Network (CNN), this project aims to create a model capable of accurately classifying images of cassava leaves into five categories: one healthy class and four distinct disease classes (Green Mottle Virus, Bacterial Blight, Brown Streak Disease, and Mosaic Disease).

The project is structured as a series of notebooks that guide the user from understanding common deep learning errors to building, training, and optimizing a sophisticated computer vision model for a real-world agricultural application.

### Project Overview
As the second-largest provider of carbohydrates in Africa, cassava is a key food security crop grown by smallholder farmers because it can withstand harsh conditions. At least 80% of household farms in Sub-Saharan Africa grow this starchy root, but viral diseases are a major source of poor yields. With the help of data science, it may be possible to identify common diseases so they can be treated.

Existing methods of disease detection require farmers to solicit the help of government-funded agricultural experts to visually inspect and diagnose the plants. This suffers from being labor-intensive, with a low supply of experts and high costs. As an added challenge, effective solutions for farmers must perform well under significant constraints, since African farmers may only have access to mobile-quality cameras and low-bandwidth internet.

To combat this, this project leverages artificial intelligence to provide rapid and accurate diagnosis of crop diseases from images, helping farmers protect their yields. The project uses the Cassava Plant Disease Kaggle Dataset, which contains 21,367 labeled images collected during a regular survey in Uganda. Most images were crowdsourced from farmers taking photos of their gardens and were annotated by experts at the National Crops Resources Research Institute (NaCRRI) in collaboration with the AI lab at Makerere University, Kampala. This dataset realistically represents what farmers would need to diagnose in real life.

This project uses the **Cassava Plant Disease Kaggle Dataset** to develop a robust classification model.

### Technologies and Concepts
- Core Framework: PyTorch, Torchvision
- Data Handling: Pandas, NumPy, PIL
- Visualization: Matplotlib
- Machine Learning Tools: Scikit-learn
- Deep Learning Concepts:
    - Convolutional Neural Networks (CNNs)
    - Transfer Learning (using a pre-trained ResNet50 model)
- Data Preprocessing & Normalization
    - Handling Class Imbalance (Undersampling)
    - K-Fold Cross-Validation
- Advanced Training Callbacks:
    - Learning Rate Scheduling
    - Early Stopping
    - Model Checkpointing
    - Model Evaluation (Accuracy, Loss, Confusion Matrix)

### Notebook Breakdown
This project is divided into five key notebooks, each building upon the last.

1. #### Debugging_PyTorch_Errors.ipynb
This educational notebook serves as a primer on debugging common RuntimeErrors encountered when building models in PyTorch. It demonstrates how to interpret stack traces and resolve issues related to:

Incorrect Input Layer Size: Mismatches between input tensor dimensions and the first layer's in_features.
Duplicate Layers: Errors arising from accidentally adding the same layer twice.
Missing Flatten Layer: Dimension errors when transitioning from convolutional layers to linear layers.
Incorrect Dimensions After Flattening: Calculating the wrong number of features for the first linear layer after the flatten operation.

2. #### Data_Exploration_and_Preprocessing.ipynb
This notebook focuses on preparing the dataset for training. Key activities include:

Data Loading: Loading the image dataset from the directory structure.
Data Visualization: Sampling and displaying images from each of the five classes to understand the visual characteristics.
Initial Transformations: Creating a torchvision.transforms pipeline to resize images and convert them to tensors.
Normalization: Calculating the mean and standard deviation of the dataset to normalize the image tensors.
Handling Class Imbalance: Identifying that the classes are unbalanced and implementing undersampling to create a new, balanced dataset where each class has an equal number of images. This prevents the model from being biased towards majority classes.

3. #### Baseline_CNN_Model.ipynb
In this notebook, a baseline Convolutional Neural Network is built from scratch to establish initial performance.

Model Architecture: A simple CNN is constructed using torch.nn.Sequential with several Conv2d, ReLU, MaxPool2d, and Linear layers.
Data Splitting: The data is split into 80% training and 20% validation sets.
Model Training: The model is trained for 15 epochs.
Overfitting Analysis: The results show a classic case of overfitting, where training accuracy continuously improves while validation accuracy stagnates and validation loss increases. This demonstrates the need for more advanced techniques.

4. #### Transfer_Learning_with_KFold.ipynb
This notebook introduces a more powerful approach using Transfer Learning and a more robust validation strategy.

Transfer Learning: A pre-trained ResNet50 model is loaded. Its weights are frozen to leverage its learned features, and the final classification layer is replaced with a new, custom classifier suited for our 5-class problem.
K-Fold Cross-Validation: Instead of a single train/validation split, KFold cross-validation (with k=5) is used to train and validate the model on different subsets of the data, providing a more reliable measure of its performance.
Training Loop: The model is trained for 6 epochs on each of the 5 folds, and the performance metrics are averaged.

5. #### Advanced_Training_and_Submission.ipynb
This final notebook refines the training process with advanced callbacks and prepares a submission file for the competition.

Optimized Training with Callbacks: A custom training loop is implemented to include:
Learning Rate Scheduling (StepLR): The learning rate is automatically reduced during training to help the model converge to a better minimum.
Early Stopping: Training is automatically halted if the validation loss does not improve for 5 consecutive epochs, preventing overfitting and saving time.
Model Checkpointing: The model's state is saved every time a new best validation loss is achieved, ensuring the best-performing model is preserved.
Model Evaluation: The final model's performance is evaluated using loss/accuracy curves and a confusion matrix.
Submission File Generation: The best model is used to predict probabilities on the unseen test set, and the results are formatted into a submission.csv file as required by the competition.

### How to Run
1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  It is recommended to create a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  Install the required packages:
    ```bash
    pip install torch torchvision opencv-python matplotlib pandas pyyaml torchinfo
    ```
4. Run the notebooks:
    - Launch Jupyter and run the notebooks 
    Note that training in notebooks 03, 04, and 05 can be time-consuming. Pre-trained models are provided within the notebooks to allow for faster exploration.


### Conclusion
This project successfully demonstrates the end-to-end workflow of a computer vision project, from data preparation to advanced model optimization. It highlights an iterative development process, starting with a simple baseline, identifying its limitations (overfitting), and progressively incorporating advanced techniques like transfer learning, K-Fold cross-validation, and training callbacks to build a high-performing and robust model. The final output is a competition-ready submission file for classifying cassava leaf diseases, showcasing a practical application of AI in modern agriculture.

🙏 Acknowledgements & License
This file © 2024 by WorldQuant University is licensed under CC BY-NC-ND 4.0.