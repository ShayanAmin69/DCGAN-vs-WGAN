# DCGAN vs WGAN Comparison App

This repository contains a machine learning web application that compares the performance and outputs of two Generative Adversarial Networks: **DCGAN** (Deep Convolutional GAN) and **WGAN** (Wasserstein GAN). 

The app is currently hosted and running live on Hugging Face Spaces!
👉 **[Try the Live App Here](https://huggingface.co/spaces/ShayanAmin/DCGANvsWGAN)** ## Repository Contents

* **`app.py`**: The main application script that runs the user interface and generates the images.
* **`dcgan_generator_final.pt`**: The trained PyTorch model weights for the DCGAN generator.
* **`wgan_generator_final.pt`**: The trained PyTorch model weights for the WGAN generator.
* **`requirements.txt`**: A list of the required Python libraries needed to run the app.

## How to Run Locally

If you want to run this application on your own computer, follow these steps:

**1. Clone or download the repository:**
Download the files to a local folder and navigate to it in your terminal.

**2. Install the dependencies:**
Make sure you have Python installed, then install the required libraries by running:
```bash
pip install -r requirements.txt
