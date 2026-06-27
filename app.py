import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import json

class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3,32,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3,padding=1)
        self.conv3 = nn.Conv2d(64,128,kernel_size=3,padding=1)

        self.pooling = nn.MaxPool2d(2,2)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

        self.Linear = nn.Linear(128 * 16 * 16,128)
        self.output = nn.Linear(128,3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pooling(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.pooling(x)
        x = self.relu(x)

        x = self.conv3(x)
        x = self.pooling(x)
        x = self.relu(x)

        x = self.flatten(x)
        x = self.Linear(x)
        x = self.output(x)

        return x
    
device = torch.device("cpu")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

model = Net().to(device)
model.load_state_dict(torch.load("Model/animal_classifier.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.ConvertImageDtype(torch.float)
])

def predict(image):
    image = image.convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)[0]
    print(probabilities)
    print(class_names)
    predicted = torch.argmax(probabilities).item()
    return (
        class_names[predicted],
        probabilities[predicted].item() * 100,
        probabilities.cpu().numpy()
    )

st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="centered"
)

st.title("Animal Image Classifier")
st.write("Upload an image to classify it.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):

        prediction, confidence, probs = predict(image)

        st.success(f"Prediction: **{prediction.upper()}**")
        st.write(f"Confidence: **{confidence:.2f}%**")

        st.markdown("---")
        st.subheader("All Classes")

        for cls, prob in sorted(
            zip(class_names, probs),
            key=lambda x: x[1],
            reverse=True
        ):
            st.write(f"**{cls.upper()}**")
            st.progress(float(prob))
            st.write(f"{prob*100:.2f}%")