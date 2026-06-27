# Animal Image Classifier

A deep learning application for animal image classification built with **PyTorch** and deployed using **Streamlit**.

## Features

- Upload an image (.jpg, .jpeg, .png)
- Predict the animal class
- Display confidence score
- Show confidence for all classes using progress bars

## Classes

- Cat
- Dog
- Wild

## Project Structure

Animal_Classifier/
│── app.py
│── animal_classifier.pth
│── class_names.json
│── requirements.txt
└── README.md

## Technologies

- Python
- PyTorch
- Streamlit
- TorchVision
- Pillow

## Model

- Framework: PyTorch
- Input Size: 128 × 128
- CNN with 3 Convolutional Layers
- Output Classes: 3