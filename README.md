# Cat and Dog CNN — Learning Project

This project is a guided introduction to image classification with a convolutional neural network (CNN). The goal is to learn how to prepare labeled images, train a model to distinguish cats from dogs, evaluate its performance, and use it to make predictions.

> The repository is a learning project. Follow the stages below as the code is developed, and fill in the project-specific commands and results when they are available.

## Learning steps

### 1. Define the problem

Image classification means assigning an image to a category. Here, there are two categories: **cat** and **dog**. A model learns patterns from labeled examples and predicts a category for images it has not seen before.

### 2. Set up the project environment

1. Install a supported version of Python.
2. Open a terminal in the project directory.
3. Create and activate a virtual environment.
4. Install the libraries used by the project, such as its chosen deep-learning framework and image-processing tools.
5. Record the dependencies in the project's dependency file so the setup can be repeated.

Use the framework and commands specified by the project rather than mixing instructions for different frameworks.

### 3. Obtain and inspect the dataset

1. Choose a cat-and-dog image dataset that you are allowed to use.
2. Read its license and instructions before downloading or sharing it.
3. Check how images and labels are organized and confirm that both classes are present.
4. Create separate training and validation sets. Keep a test set, if available, untouched until final evaluation.
5. Check class counts and inspect sample images to find missing, unreadable, or incorrectly labeled files.

Do not train on validation or test images. Keeping these sets separate gives a more trustworthy measure of performance on new images.

### 4. Prepare the images

Create a data-loading pipeline that:

1. Opens each image and handles image formats consistently.
2. Resizes images to the input dimensions expected by the model.
3. Converts pixel values into numeric tensors and applies consistent scaling.
4. Converts labels to the format expected by the model.
5. Batches the data and shuffles the training set when appropriate.

Preview a batch of images and labels before training. This helps catch preprocessing and labeling errors early.

### 5. Build a baseline CNN

Start with a small, understandable model. Convolution layers learn image features, pooling layers reduce spatial dimensions, and a final classification layer predicts a class. Select the output layer, label encoding, and loss function as a compatible set. Keep the first model simple so it provides a useful baseline.

### 6. Train the model

1. Train using the training set.
2. Measure validation performance during training without using validation examples to update the model.
3. Track loss and accuracy for each epoch.
4. Save the model and the settings used for the experiment.

Record the number of epochs and any other settings so you can reproduce the run.

### 7. Evaluate the results

Evaluate the final model on data that was not used for training. Review more than a single accuracy score: inspect incorrect predictions and, when available, per-class results. If training performance is much better than validation performance, the model may be overfitting. If both are poor, the model may be underfitting or the data pipeline may need checking.

### 8. Improve through experiments

Change one thing at a time and compare it with the baseline. Possible experiments include data augmentation, model size, input resolution, or training settings. Keep a record of each change and its validation results. Avoid choosing changes based on the test set.

### 9. Make a prediction

Load the saved model and a new image. Apply the same resizing and scaling used during training, then run inference and display the predicted class. If the model provides a score, describe it as a model confidence score—not a guarantee that the prediction is correct.

## Running the project

Add the exact commands here once the scripts and dependencies are in place. A typical workflow is:

1. Set up the environment and install dependencies.
2. Place the dataset in the expected directory.
3. Run the data preparation or loading step.
4. Run the training script.
5. Run evaluation and prediction scripts.

## Learning log

Use this section to make the learning progress visible:

| Stage | What I learned / result |
| --- | --- |
| Dataset and labels | _Add notes_ |
| Preprocessing | _Add notes_ |
| Baseline model | _Add model details_ |
| Training | _Add settings and observations_ |
| Evaluation | _Add metrics and mistakes observed_ |
| Experiments | _Add each change and its result_ |

## Key takeaways

- Good labels and a reliable data pipeline are essential to model quality.
- Separate training, validation, and test data to evaluate fairly.
- A baseline makes later experiments easier to understand.
- Metrics and example predictions help explain what the model gets right and wrong.
- Documenting experiments makes results reproducible.
