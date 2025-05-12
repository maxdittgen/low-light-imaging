# Saliency-Guided Burst Denoising for Low-Light Photography

This is the offical implimentation of our final project for CS 6682: Saliency-Guided Burst Denoising for Low-Light Photography. 
This project aims to create a burst imaging pipeline and editing suite that allows photographers to  modify the appearance of 
moving objects after capturing a low-light burst. We leverage real-time object detection models (YOLO) to detect moving, salient 
objects throughout an image burst and perform saliency-aware denoising. We then implement an interactive application that allows 
users to pass their bursts through our pipeline before exploring several possible appearances of any moving object in their scene.


# Repo Structure 
The basic setup of this repository is as follows: 

<pre>low-light-imaging/
|-- src/ # Source code
  \__ saliency.py # Functions for salient object detection and postprocessing
  \__ stacking.py # Functions to align and average image bursts
|-- main.py # Main entry point to launch the UI
|-- README.md # Project documentation
\__ requirements.txt # Python dependencies  </pre>


## Setup

This project requires you to take burst images and save each of the frames as a separate file in a directory. If you would like an 
example of such a file, you can download from [this google drive link](https://drive.google.com/drive/folders/1_eYYNbLVvF2MgyWYEGBRZfzIHd66oCYf?usp=sharing)
and save it on your computer. While you can save it anywhere, it's recommended you save it in this repo. 

1. It's recommended you use Python version 3.11, and you work on a `pyenv` environment. 

<pre>
  python3 -m venv lowlight_venv
  source lowlight_venv/bin/activate
</pre>

2. Install dependencies
<pre>pip install -r requirements.txt</pre>

3. Run `main.py`

<pre>python main.py</pre>

An interactive window should pop up. You can upload your directory of burst images and edit your burst photography photos. 
